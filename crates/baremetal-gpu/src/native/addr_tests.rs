//! The pool-offset contract on Metal ([`super::addr`]): synthetic GFX10 programs of our own,
//! assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`, translated with the
//! host's options, converted by Apple's Metal Shader Converter with the host's root layout and run on
//! the GPU. They read and write title memory at addresses they compute (a global load, a scalar load
//! through a pointer loaded from memory, global stores through an SGPR base and through a VGPR pair,
//! an atomic), at title addresses no CPU pointer is at: the pool is shown to the title at addresses
//! the process never mapped, and the results are read from the pool's own mapping. Skipped without
//! the Metal Shader Converter.

use crate::native::list::NativeList;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, Topology};
use baremetal_metal::mem::Alias;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::{HostShader, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

/// Every lane: `dst[tid] = src[tid] + **(src + 0x1000)`; the same again at `dst + 1024` through a
/// 64-bit VGPR address; `dst[+2040] += 1`. `s[0:1]` is `src`, `s[2:3]` is `dst`.
const COMPUTED: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xF404_0100,
    0xFA00_1000, // s_load_dwordx2 s[4:5], s[0:1], 0x1000
    0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xF400_0182,
    0xFA00_0000, // s_load_dword s6, s[4:5], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x4A04_0406, // v_add_nc_u32_e32 v2, s6, v2
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0x7E0C_0202, // v_mov_b32_e32 v6, s2
    0x7E0E_0203, // v_mov_b32_e32 v7, s3
    0xD70F_6A06,
    0x0002_0306, // v_add_co_u32 v6, vcc, v6, v1
    0x500E_0E80, // v_add_co_ci_u32_e32 v7, vcc, 0, v7, vcc
    0xDC70_8400,
    0x007D_0206, // global_store_dword v[6:7], v2, off offset:1024
    0x7E10_0280, // v_mov_b32_e32 v8, 0
    0x7E12_0281, // v_mov_b32_e32 v9, 1
    0xDCC8_87F8,
    0x0002_0908, // global_atomic_add v8, v9, s[2:3] offset:2040
    0xBF81_0000, // s_endpgm
];

/// `s_absdiff_i32 s4, s2, s3` and its SCC, stored by every lane to `s[0:1]` and 256 bytes on.
const ABSDIFF: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0x9604_0302, // s_absdiff_i32 s4, s2, s3
    0x8505_8081, // s_cselect_b32 s5, 1, 0
    0x7E04_0204, // v_mov_b32_e32 v2, s4
    0x7E06_0205, // v_mov_b32_e32 v3, s5
    0xDC70_8000,
    0x0000_0201, // global_store_dword v1, v2, s[0:1]
    0xDC70_8100,
    0x0000_0301, // global_store_dword v1, v3, s[0:1] offset:256
    0xBF81_0000, // s_endpgm
];

/// `dst[tid] = src[tid] + 0x55` stored to `s[2:3]`, and the same value stored to `s[4:5]`, where
/// the pointers may point at memory no pool shows.
const MISSES: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x4A04_04FF,
    0x0000_0055, // v_add_nc_u32_e32 v2, 0x55, v2
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xDC70_8000,
    0x0004_0201, // global_store_dword v1, v2, s[4:5]
    0xBF81_0000, // s_endpgm
];

/// A wave64 lane mask joined with data at a uniform loop's header: lanes below 40, then on each
/// back edge that number shifted right by 4 and passed through VGPRs (data). Every lane stores its
/// bit of the last pass's number to `s[0:1]`: lane < 36, the low dword's for lanes below 32 and
/// the high dword's above.
const MASK_DATA_JOIN: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0x7D88_00A8, // v_cmp_gt_u32_e32 vcc, 40, v0
    0x8786_7E6A, // s_and_b64 s[6:7], vcc, exec
    0xBE88_0380, // s_mov_b32 s8, 0
    0xD501_0004,
    0x0019_0280, // header: v_cndmask_b32_e64 v4, 0, 1, s[6:7]
    0x9086_8406, // s_lshr_b64 s[6:7], s[6:7], 4
    0x7E0A_0206, // v_mov_b32_e32 v5, s6
    0x7E0C_0207, // v_mov_b32_e32 v6, s7
    0x7E0C_0505, // v_readfirstlane_b32 s6, v5
    0x7E0E_0506, // v_readfirstlane_b32 s7, v6
    0x8008_8108, // s_add_u32 s8, s8, 1
    0xBF0A_8208, // s_cmp_lt_u32 s8, 2
    0xBF85_FFF6, // s_cbranch_scc1 header
    0xDC70_8000,
    0x0000_0401, // global_store_dword v1, v4, s[0:1]
    0xBF81_0000, // s_endpgm
];

/// A 64-lane compute shader whose user SGPRs `s0..s<sgprs>` are root constants, translated the way
/// the host translates, from machine code of our own in a container of no parts.
fn shader(words: &[u32], sgprs: u32) -> HostShader {
    translate(words, sgprs, shaders::options())
}

fn translate(words: &[u32], sgprs: u32, options: baremetal_shader::emit::Options) -> HostShader {
    translate_io(words, sgprs, 0, 64, options)
}

/// [`translate`] with more of `COMPUTE_PGM_RSRC2` set (`rsrc2`: LDS, system SGPRs) and `threads` in
/// a group.
pub(super) fn translate_io(
    words: &[u32],
    sgprs: u32,
    rsrc2: u32,
    threads: u32,
    options: baremetal_shader::emit::Options,
) -> HostShader {
    translate_wave(words, sgprs, rsrc2, threads, true, options)
}

/// [`translate_io`] of a program of 64-lane waves (`wave64`) or 32, structured for dispatches of
/// thread counts when `options` ask for them (as `translate_with` does).
pub(super) fn translate_wave(
    words: &[u32],
    sgprs: u32,
    rsrc2: u32,
    threads: u32,
    wave64: bool,
    options: baremetal_shader::emit::Options,
) -> HostShader {
    try_translate_wave(words, sgprs, rsrc2, threads, wave64, options).expect("emit")
}

/// [`translate_wave`], or what the translation refuses.
pub(super) fn try_translate_wave(
    words: &[u32],
    sgprs: u32,
    rsrc2: u32,
    threads: u32,
    wave64: bool,
    options: baremetal_shader::emit::Options,
) -> Result<HostShader, baremetal_shader::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: sgprs << 1 | rsrc2,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    try_translate_native(&native, options)
}

/// A 64-lane compute shader with root constants in `s0..s3` and a root view (`kind`, a root
/// descriptor in root slot 1) in `s4:s5`, translated the way the host translates.
fn translate_root_view(words: &[u32], kind: ResourceType) -> HostShader {
    let mut native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    native.layout.push(RootParam { root: RootType::Descriptor, sgprs: 2, user_data: 4, slot: 1, ..native.layout[0] });
    native.used.push(UsedResource {
        kind,
        root: RootType::Descriptor,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 2,
        user_data: 4,
        slot: 1,
    });
    try_translate_native(&native, shaders::options()).expect("emit")
}

/// [`try_translate_wave`] of a program built by the caller (its own root layout and resources).
pub(super) fn try_translate_native(
    native: &NativeProgram,
    options: baremetal_shader::emit::Options,
) -> Result<HostShader, baremetal_shader::ShaderError> {
    let mut p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    p.thread_counts = options.thread_counts;
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    // A container of no parts: `DXBC`, a digest, version 1.0, its size, no parts.
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty).expect("container");
    emit_with(&c, native, &p, &st, &io, &res, options)
}

pub(super) fn title() -> Option<Title<Metal>> {
    if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
        && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
    {
        baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
        return None;
    }
    Some(Title::new(
        Metal::for_shader_test()?,
        Arc::new(crate::native::memory::PoolTable::default()),
    ))
}

/// Title addresses nothing in this process is mapped at.
pub(super) const VA_A: u64 = 0x12_3450_0000;
const VA_B: u64 = 0x7000_0000;
const POOL: usize = 0x10_0000;
pub(super) const CANARY: u32 = 0xEEEE_EEEE;

/// A pool of 1 MiB filled with a canary, shown at `VA_A` (512 KiB from pool offset 0x2_0000) and
/// `VA_B` (128 KiB from the pool's start).
pub(super) struct Fixture {
    mem: Alias,
    info: PoolInfo,
}

impl Fixture {
    pub(super) fn new(t: &Title<Metal>) -> Fixture {
        Fixture::with_id(t, 1)
    }

    fn with_id(t: &Title<Metal>, id: usize) -> Fixture {
        let mem = Alias::new(POOL).unwrap();
        let info = PoolInfo {
            id,
            base: mem.primary as usize,
            len: POOL,
            memory_entry: None,
        };
        let f = Fixture { mem, info };
        f.put(0, &[CANARY; POOL / 4]);
        let m = t.host.memory();
        m.pool_created(&f.info);
        m.mapped(VA_A as usize, 0x8_0000, &f.info, 0x2_0000);
        m.mapped(VA_B as usize, 0x2_0000, &f.info, 0);
        f
    }

    pub(super) fn put<T: Copy>(&self, at: usize, v: &[T]) {
        // SAFETY: inside the pool's own mapping; the GPU is idle.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.mem.primary.add(at).cast(), v.len()) };
    }

    pub(super) fn get(&self, at: usize, n: usize) -> Vec<u32> {
        // SAFETY: inside the pool's own mapping; read after the fence wait.
        unsafe { std::slice::from_raw_parts(self.mem.primary.add(at).cast::<u32>(), n).to_vec() }
    }
}

pub(super) fn dispatch(t: &mut Title<Metal>, shader: &HostShader, root: &[u32], heap: bool) {
    let Pipe::Compute(pso) = t.compute_pipe(shader, "addr") else {
        panic!("not made: {:?}", t.shaders)
    };
    assert_eq!(pso.threads[1..], [1, 1]);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, root);
    if heap {
        // The title's own resource heap, 8 views of 32 bytes of its descriptor memory.
        let slots = vec![0u32; 8 * 8];
        let h = t.host.heap(HeapKind::Resource, slots.as_ptr() as u64, 8).unwrap();
        l.set_heaps(Some(&h), None);
    }
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
}

pub(super) fn halves(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

#[test]
fn ternary_float_min_max_preserves_metal_bits() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const SOURCES: u32 = 0x102 | (0x103 << 9) | (0x104 << 18);
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC30_8000, 0x0200_0001, // global_load_dword v2, v1, s[0:1]
        0xDC30_8100, 0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
        0xDC30_8200, 0x0400_0001, // global_load_dword v4, v1, s[0:1] offset:512
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xD554_0005, SOURCES, // v_max3_f32 v5, v2, v3, v4
        0xD551_0006, SOURCES, // v_min3_f32 v6, v2, v3, v4
        0xDC70_8300, 0x0000_0501, // global_store_dword v1, v5, s[0:1] offset:768
        0xDC70_8400, 0x0000_0601, // global_store_dword v1, v6, s[0:1] offset:1024
        0xBF81_0000, // s_endpgm
    ];
    let cs = shader(&words, 2);
    let values = [
        f32::NEG_INFINITY.to_bits(),
        (-3.0f32).to_bits(),
        0x8080_0000,
        0x8000_0001,
        (-0.0f32).to_bits(),
        0,
        1,
        0x0080_0000,
        3.0f32.to_bits(),
        f32::INFINITY.to_bits(),
        0x7FC0_0001,
        0xFFC0_0002,
        0x7F80_0001,
        0xFF80_0002,
    ];
    let mut cases = Vec::new();
    for a in values {
        for b in values {
            for c in values {
                cases.push([a, b, c]);
            }
        }
    }

    let base = 0x2_0000;
    let mut nan_results = Vec::new();
    for batch in cases.chunks(64) {
        for column in 0..3 {
            let input = batch.iter().map(|row| row[column]).collect::<Vec<_>>();
            f.put(base + column * 256, &input);
        }
        dispatch(&mut t, &cs, &halves(VA_A), false);
        let max = f.get(base + 768, batch.len());
        let min = f.get(base + 1024, batch.len());
        for ((&input, got_max), got_min) in batch.iter().zip(max).zip(min) {
            let numbers = input
                .map(|bits| {
                    let bits = if bits & 0x7F80_0000 == 0 { bits & 0x8000_0000 } else { bits };
                    f32::from_bits(bits)
                })
                .into_iter()
                .filter(|f| !f.is_nan());
            if let Some(want_max) = numbers.clone().max_by(f32::total_cmp) {
                let want_min = numbers.min_by(f32::total_cmp).unwrap();
                assert_eq!(got_max, want_max.to_bits(), "max {input:08x?}");
                assert_eq!(got_min, want_min.to_bits(), "min {input:08x?}");
            } else {
                assert!(f32::from_bits(got_max).is_nan(), "max {input:08x?}");
                assert!(f32::from_bits(got_min).is_nan(), "min {input:08x?}");
                nan_results.push([got_max, got_min]);
            }
        }
    }
    eprintln!("ternary min/max NaN bits: {nan_results:08x?}");
}

/// Expectations of [`COMPUTED`] with `src` at pool offset `src_at`, `dst` at `dst_at`.
fn check_computed(f: &Fixture, src_at: usize, dst_at: usize) {
    let first = f.get(dst_at, 64);
    let second = f.get(dst_at + 1024, 64);
    for i in 0..64u32 {
        let want = i * 3 + 1 + 0xBEEF;
        assert_eq!(first[i as usize], want, "dst[{i}]");
        assert_eq!(second[i as usize], want, "dst2[{i}]");
    }
    assert_eq!(f.get(dst_at + 2040, 1), [64], "the atomic");
    // Nothing else was written: the source, the pointer's target and the stretch between.
    assert_eq!(f.get(src_at, 64), (0..64).map(|i| i * 3 + 1).collect::<Vec<u32>>());
    assert_eq!(f.get(dst_at + 256, 192), [CANARY; 192]);
    assert_eq!(f.get(dst_at + 1280, 190), [CANARY; 190]);
    assert_eq!(f.get(dst_at + 2044, 1), [CANARY]);
}

fn prepare_computed(f: &Fixture, src_at: usize, dst_at: usize) {
    f.put(src_at, &(0..64u32).map(|i| i * 3 + 1).collect::<Vec<_>>());
    // At src + 0x1000, a pointer to VA_B + 0x100, where there is 0xBEEF.
    f.put(src_at + 0x1000, &[VA_B + 0x100]);
    f.put(0x100, &[0xBEEFu32]);
    f.put(dst_at + 2040, &[0u32]);
}

#[test]
fn computed_addresses_read_and_write_the_pool_at_its_title_addresses() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(COMPUTED, 4);
    // The translation as the host asks for it: the page table and nothing to mark.
    assert!(cs.memory && !cs.memory_writes && !cs.view_addresses && !cs.heap);
    prepare_computed(&f, 0x2_0000, 0x6_0000);
    let [a, b] = halves(VA_A);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], false);
    check_computed(&f, 0x2_0000, 0x6_0000);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// `s_absdiff_i32` on the GPU: |S0 - S1| of the 32-bit (wrapping) difference read as signed,
/// SCC whether it is not 0 (RDNA2 ISA, SOP2).
#[test]
fn absdiff_is_the_magnitude_of_the_signed_difference_on_the_gpu() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(ABSDIFF, 4);
    let [lo, hi] = halves(VA_A);
    for (a, b, want) in [
        (5i32, 9i32, 4u32),
        (9, 5, 4),
        (-3, 4, 7),
        (7, 7, 0),
        // The difference wraps: i32::MIN - 1 is i32::MAX; 1 - i32::MIN is 0x8000_0001, negative,
        // whose magnitude is i32::MAX again.
        (i32::MIN, 1, i32::MAX as u32),
        (1, i32::MIN, i32::MAX as u32),
        (i32::MIN, 0, 0x8000_0000),
    ] {
        dispatch(&mut t, &cs, &[lo, hi, a as u32, b as u32], false);
        assert_eq!(f.get(0x2_0000, 64), vec![want; 64], "|{a} - {b}|");
        assert_eq!(f.get(0x2_0100, 64), vec![u32::from(want != 0); 64], "SCC of |{a} - {b}|");
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// `s_sext_i32_i8` and `s_sext_i32_i16` of s2 on the GPU: the low byte and the low half
/// sign-extended to 32 bits (RDNA2 ISA, SOP1), stored to dst and dst + 256.
#[test]
fn scalar_sign_extensions_on_the_gpu() {
    const SEXT: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xBE84_1902, // s_sext_i32_i8 s4, s2
        0xBE85_1A02, // s_sext_i32_i16 s5, s2
        0x7E04_0204, // v_mov_b32_e32 v2, s4
        0x7E06_0205, // v_mov_b32_e32 v3, s5
        0xDC70_8000, 0x0000_0201, // global_store_dword v1, v2, s[0:1]
        0xDC70_8100, 0x0000_0301, // global_store_dword v1, v3, s[0:1] offset:256
        0xBF81_0000, // s_endpgm
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(SEXT, 3);
    let [lo, hi] = halves(VA_A);
    for (x, i8, i16) in [
        (0x1234_80F0u32, 0xFFFF_FFF0u32, 0xFFFF_80F0u32),
        (0xFFFF_7F70, 0x70, 0x7F70),
        (0x0000_0080, 0xFFFF_FF80, 0x80),
    ] {
        dispatch(&mut t, &cs, &[lo, hi, x], false);
        assert_eq!(f.get(0x2_0000, 64), vec![i8; 64], "s_sext_i32_i8 {x:#x}");
        assert_eq!(f.get(0x2_0100, 64), vec![i16; 64], "s_sext_i32_i16 {x:#x}");
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A VALU compare with DPP on the GPU: `v_cmp_gt_f32 vcc, v2 quad_perm:[2,3,0,1], v2` of
/// v2 = the lane index compares the value two lanes over in the quad with the lane's own, so
/// lanes 0 and 1 of each quad hold 1 and lanes 2 and 3 hold 0.
#[test]
fn a_compare_with_dpp_reads_the_quad_neighbour_on_the_gpu() {
    const DPP_CMP: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x7C08_04FA, 0xFF0C_4E02, // v_cmp_gt_f32 vcc, v2, v2 quad_perm:[2,3,0,1] bound_ctrl:1 fi:1
        0xD501_0002, 0x01A9_0280, // v_cndmask_b32 v2, 0, 1, vcc
        0xDC70_8000, 0x0000_0201, // global_store_dword v1, v2, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(DPP_CMP, 2);
    let [lo, hi] = halves(VA_A);
    dispatch(&mut t, &cs, &[lo, hi], false);
    let want: Vec<u32> = (0..64).map(|i| u32::from(i % 4 < 2)).collect();
    assert_eq!(f.get(0x2_0000, 64), want);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A per-lane `buffer_load_dword` through a buffer descriptor the program builds around its
/// constant table (`s_getpc_b64` plus an offset, 16 bytes in dword 2), as the console compiler
/// does for spline tables: lane i reads dword i & 7 of the table, and the four past its 16 bytes
/// read 0. Before, the load was refused and its value dropped, so a program using it ran on
/// without the table (a colour grading LUT of one value).
#[test]
fn a_buffer_load_through_a_descriptor_around_the_code_table_reads_it_on_the_gpu() {
    const CODE_TABLE: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xBE84_1F00, // s_getpc_b64 s[4:5] (8)
        0x8004_FF04, 56, // s_add_u32 s4, s4, 56: the table at 64
        0x8205_8005, // s_addc_u32 s5, s5, 0
        0xBE86_0390, // s_mov_b32 s6, 16
        0xBE87_03FF, 0x3101_6FAC, // s_mov_b32 s7, 0x31016fac (raw, OOB_SELECT 3)
        0x3604_0087, // v_and_b32_e32 v2, 7, v0
        0x3404_0482, // v_lshlrev_b32_e32 v2, 2, v2
        0xE030_1000, 0x8001_0302, // buffer_load_dword v3, v2, s[4:7], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC70_8000, 0x0000_0301, // global_store_dword v1, v3, s[0:1]
        0xBF81_0000, // s_endpgm
        11, 22, 33, 44, // the table
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(CODE_TABLE, 2);
    let [lo, hi] = halves(VA_A);
    dispatch(&mut t, &cs, &[lo, hi], false);
    let want: Vec<u32> = (0..64).map(|i| [11, 22, 33, 44, 0, 0, 0, 0][i % 8]).collect();
    assert_eq!(f.get(0x2_0000, 64), want);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// Run with SHADER_OPT=0 and 16384. Both preserve the same raw-view bounds and wrapping offsets.
#[test]
fn dynamic_scalar_raw_loads_keep_bounds_and_wrapping_on_metal() {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF408_0302, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 32
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF428_0404, 0x0200_0000, // s_buffer_load_dwordx4 s[16:19], s[8:11], s1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    for word in 0..4 {
        words.extend([
            0x7E02_0210 + word, // v_mov_b32 v1, s[16 + word]
            0xE070_0000 | (4 * word), 0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0
        ]);
    }
    words.push(0xBF81_0000); // s_endpgm
    let root = |root, user_data, slot| RootParam {
        root, user_data, slot, sgprs: 1, table_offset_dwords: 0, base_register: 0,
    };
    let view = |kind, offset, register| UsedResource {
        kind, root: RootType::Table, table_offset_dwords: offset, lower_bound: register,
        stride: 0, dwords: 4, user_data: 0, slot: 0,
    };
    let program = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)],
        used: vec![view(ResourceType::Srv, 0, 0), view(ResourceType::Uav, 8, 0)],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [1, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let Some(mut title) = title() else { return };
    let shader = try_translate_native(&program, shaders::options()).unwrap();
    let Pipe::Compute(pso) = title.compute_pipe(&shader, "dynamic scalar raw load") else {
        panic!("{:?}", title.shaders)
    };
    let fixture = Fixture::new(&title);
    let input = [0x1234_5678, 0x8372_019A, 0x8000_0000, 0x7FC0_FFFF];
    fixture.put(0x2_1000, &input);
    let descriptors = [0u32; 16];
    let start = descriptors.as_ptr() as u64;
    let heap = title.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut srv = [0u32; 16];
    (srv[1], srv[6], srv[8]) = (1, 4, 1);
    [srv[10], srv[11]] = halves(VA_A + 0x1000);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &srv, start);
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 4, 1);
    [uav[10], uav[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav, start + 32);
    assert!(title.host.mirror(start).unwrap());
    assert!(title.host.mirror(start + 32).unwrap());

    for offset in [0u32, 4, 12, 16, u32::MAX - 3, u32::MAX - 7] {
        let expected: Vec<_> = (0..4).map(|word| {
            let at = offset.wrapping_add(4 * word) as usize / 4;
            input.get(at).copied().unwrap_or(0)
        }).collect();
        fixture.put(0x2_0000, &[CANARY; 4]);
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.set_compute_root_constants(1, &[offset]);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&title.host, &[&list]);
        assert_eq!(fixture.get(0x2_0000, 4), expected, "offset {offset:#010x}");
    }
}

#[test]
fn compares_with_16bit_dpp_vcmpx_and_class_run_on_the_gpu() {
    // Input words at `VA_A + 0x1000` (`s[2:3]`): each lane loads its own pre-built dword into `v2`
    // (with junk in the upper 16 bits to verify `half_src` masks low 16 bits), and writes its
    // result to `VA_A` (`s[0:1]`). Expected outputs are fixed constants, independent of lowering.
    //
    // 1. `v_cmp_gt_f16 vcc, v2, v2 quad_perm:[2,3,0,1]`:
    //    Quad inputs `[1.0h, 2.0h, 4.0h, 0.5h]` -> permuted `[4.0h, 0.5h, 1.0h, 2.0h]`:
    //    `4.0 > 1.0` (1), `0.5 > 2.0` (0), `1.0 > 4.0` (0), `2.0 > 0.5` (1) -> `[1, 0, 0, 1]`.
    const DPP_CMP_F16: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000,
        0x0202_0001, // global_load_dword v2, v1, s[2:3]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7D98_04FA,
        0xFF0C_4E02, // v_cmp_gt_f16 vcc, v2, v2 quad_perm:[2,3,0,1] bound_ctrl:1 fi:1
        0xD501_0002,
        0x01A9_0280, // v_cndmask_b32 v2, 0, 1, vcc
        0xDC70_8000,
        0x0000_0201, // global_store_dword v1, v2, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    // 2. `v_cmp_lt_i16 vcc, v2, v2 row_shr:1 bound_ctrl:1`:
    //    Alternating `[-5i16 (0xFFFB), +7i16 (0x0007)]`:
    //    Row-start lanes `0, 16, 32, 48` compare `0 < -5` (0); other even lanes compare `7 < -5`
    //    (0); odd lanes compare `-5 < 7` (1) -> `[0, 1]` repeated across all 64 lanes.
    const DPP_CMP_I16: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000,
        0x0202_0001, // global_load_dword v2, v1, s[2:3]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7D12_04FA,
        0xFF08_1102, // v_cmp_lt_i16 vcc, v2, v2 row_shr:1 bound_ctrl:1
        0xD501_0002,
        0x01A9_0280, // v_cndmask_b32 v2, 0, 1, vcc
        0xDC70_8000,
        0x0000_0201, // global_store_dword v1, v2, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    // 3. `v_cmp_class_f16 vcc, v2, v3 quad_perm:[3,2,1,0]`:
    //    Quad inputs `[1.0h (0x3C00), +inf (0x7C00), -inf (0xFC00), -0.0h (0x8000)]`, class mask
    //    `0x204` (`+inf` bit 9 | `-inf` bit 2). Reversed quad `[-0.0h, -inf, +inf, 1.0h]` matches
    //    `+-inf` in lanes 1 and 2 of each quad -> `[0, 1, 1, 0]`.
    const DPP_CLASS_F16: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000,
        0x0202_0001, // global_load_dword v2, v1, s[2:3]
        0x7E06_02FF,
        0x0000_0204, // v_mov_b32 v3, 0x204
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7D1E_06FA,
        0xFF0C_1B02, // v_cmp_class_f16 vcc, v2, v3 quad_perm:[3,2,1,0] bound_ctrl:1 fi:1
        0xD501_0002,
        0x01A9_0280, // v_cndmask_b32 v2, 0, 1, vcc
        0xDC70_8000,
        0x0000_0201, // global_store_dword v1, v2, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    // 4. `v_cmpx_eq_u16 v2, v2 quad_perm:[1,0,3,2]`:
    //    Quad inputs `[11u16, 11u16, 22u16, 33u16]` -> swapped `[11, 11, 33, 22]`: only lanes 0
    //    and 1 of each quad stay active in `EXEC` and store `77`; lanes 2 and 3 keep `CANARY`.
    const DPP_CMPX_U16: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000,
        0x0202_0001, // global_load_dword v2, v1, s[2:3]
        0x7E06_02FF,
        0x0000_004D, // v_mov_b32 v3, 77
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0x7D74_04FA,
        0xFF0C_B102, // v_cmpx_eq_u16 v2, v2 quad_perm:[1,0,3,2] bound_ctrl:1 fi:1
        0xDC70_8000,
        0x0000_0301, // global_store_dword v1, v3, s[0:1]
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xBF81_0000, // s_endpgm
    ];

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [out_lo, out_hi] = halves(VA_A);
    let [in_lo, in_hi] = halves(VA_A + 0x1000);
    let args = [out_lo, out_hi, in_lo, in_hi];

    f.put(0x2_0000, &[CANARY; 64]);
    let in_f16: Vec<u32> = [0xCAFE_3C00u32, 0xBEEF_4000, 0x1234_4400, 0x9999_3800].repeat(16);
    f.put(0x2_1000, &in_f16);
    let cs_f16 = shader(DPP_CMP_F16, 4);
    dispatch(&mut t, &cs_f16, &args, false);
    assert_eq!(f.get(0x2_0000, 64), [1u32, 0, 0, 1].repeat(16));

    f.put(0x2_0000, &[CANARY; 64]);
    let in_i16: Vec<u32> = [0xDEAD_FFFBu32, 0x0001_0007].repeat(32);
    f.put(0x2_1000, &in_i16);
    let cs_i16 = shader(DPP_CMP_I16, 4);
    dispatch(&mut t, &cs_i16, &args, false);
    assert_eq!(f.get(0x2_0000, 64), [0u32, 1].repeat(32));

    f.put(0x2_0000, &[CANARY; 64]);
    let in_class: Vec<u32> = [0x7FFF_3C00u32, 0x0000_7C00, 0x1111_FC00, 0xFFFF_8000].repeat(16);
    f.put(0x2_1000, &in_class);
    let cs_class = shader(DPP_CLASS_F16, 4);
    dispatch(&mut t, &cs_class, &args, false);
    assert_eq!(f.get(0x2_0000, 64), [0u32, 1, 1, 0].repeat(16));

    f.put(0x2_0000, &[CANARY; 64]);
    let in_cmpx: Vec<u32> = [0xAAAA_000Bu32, 0xBBBB_000B, 0xCCCC_0016, 0xDDDD_0021].repeat(16);
    f.put(0x2_1000, &in_cmpx);
    let cs_cmpx = shader(DPP_CMPX_U16, 4);
    dispatch(&mut t, &cs_cmpx, &args, false);
    assert_eq!(f.get(0x2_0000, 64), [77u32, 77, CANARY, CANARY].repeat(16));

    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn a_fragment_buffer_reads_the_pool_and_checks_record_bounds_in_guessed_and_described_pipelines() {
    let vertex = SCREEN_TRIANGLE;
    let pixel = [
        0x8004_9000, // s_add_u32 s4, s0, 16
        0x8205_8080, // s_addc_u32 s5, 0, 0
        0x8805_FF05, 0x0010_0000, // s_or_b32 s5, s5, 0x100000
        0xBE86_0382, // s_mov_b32 s6, 2
        0xBE87_03FF, 0x0001_4FAC, // s_mov_b32 s7, 0x14fac
        0x7E00_0281, // v_mov_b32 v0, 1
        0xE030_2004, 0x8001_0200, // buffer_load_dword v2, v0, s[4:7], 0 idxen offset:4
        0xE030_2010, 0x8001_0300, // buffer_load_dword v3, v0, s[4:7], 0 idxen offset:16
        0x7E00_0282, // v_mov_b32 v0, 2
        0xE030_2000, 0x8001_0400, // buffer_load_dword v4, v0, s[4:7], 0 idxen
        0xF420_0202, 0xFA00_0004, // s_buffer_load_dword s8, s[4:7], 4
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x7E0A_0208, // v_mov_b32 v5, s8
        0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32], meta: &[u8]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
        shaders::translate(&c).unwrap()
    };
    let vs = translate(HwStage::Vs, &vertex, &[0; 0x10]);
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0.
    let ps = translate(HwStage::Ps, &pixel, &meta);
    let Some(msc) = baremetal_metal::msc::converter_for_test() else { return };
    let layout = crate::native::list::Binding::of(&ps).layout().unwrap();
    msc.convert_with(&ps.dxil, None, Some(&layout), false).unwrap();
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let mut t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
    let f = Fixture::new(&t);
    f.put(20, &[1.0f32]); // base + 4
    f.put(36, &[0.5f32]); // base + 1 * stride + 4
    f.put(48, &[1.0f32]); // backing memory at the address of both out-of-bounds reads

    let guessed = Graphics::guess_base()
        .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    // The same shaders in a pipeline the title describes (a stream naming one R8G8B8A8_UNORM
    // target): it gets the page table too (was refused, "reads title memory through the page
    // table in a graphics pipeline").
    let mut rts = 15u32.to_le_bytes().to_vec();
    for f in [28u32, 0, 0, 0, 0, 0, 0, 0, 1] {
        rts.extend(f.to_le_bytes());
    }
    rts.extend([0; 4]);
    // No culling (D3D12_RASTERIZER_DESC: solid fill, cull none, depth clip on).
    let raster: Vec<u8> = [10u32, 3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut described = Graphics::default();
    // SAFETY: whole render-target-formats and rasterizer subobjects.
    unsafe {
        described.read(15, rts.as_ptr());
        described.read(10, raster.as_ptr());
    }
    assert!(!described.is_guessed());
    for state in [guessed, described] {
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "computed fragment") else {
            panic!("{:?}", t.shaders);
        };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        list.set_graphics_root_constants(0, &[VA_B as u32]);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
        let mut pixels = [0; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
        assert_eq!(&pixels[(4 * 8 + 4) * 4..][..4], [128, 0, 0, 255], "guessed: {}", state.is_guessed());
    }
}

/// A guessed vertex shader of the triangle over the whole target.
pub(super) const SCREEN_TRIANGLE: [u32; 13] = [
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0xD501_0001, 0x01A9_FEF3, 0x4040_0000, // v_cndmask_b32 v1, -1.0, 3.0, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0xD501_0002, 0x01A9_FEF3, 0x4040_0000, // v_cndmask_b32 v2, -1.0, 3.0, vcc
    0x7E06_0280, // v_mov_b32 v3, 0
    0x7E08_02F2, // v_mov_b32 v4, 1.0
    0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
    0xBF81_0000, // s_endpgm
];

/// A pixel program's wave maximum, finished by the compiler only in lanes 32..63, read at lane
/// 63 inside a later whole-wave section (and shifted there by a scalar step) and after it:
/// (39 >> 1, 39) out as unorm bytes.
#[test]
fn a_pixel_wave_maximum_read_at_its_last_lane_is_drawn() {
    let pixel = [
        0x7E00_02A7, // v_mov_b32_e32 v0, 39
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x2802_02FA, 0xFF04_B101, // v_max_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2] fi:1
        0x2802_02FA, 0xFF04_4E01, // v_max_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1] fi:1
        0x2802_02FA, 0xFF05_4101, // v_max_u32_dpp v1, v1, v1 row_half_mirror fi:1
        0x2802_02FA, 0xFF05_4001, // v_max_u32_dpp v1, v1, v1 row_mirror fi:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x2802_0501, // v_max_u32_e32 v1, v1, v2
        0xD760_000A, 0x0201_0101, // v_readlane_b32 s10, v1, 0
        0x2802_020A, // v_max_u32_e32 v1, s10, v1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD760_000E, 0x0201_7F01, // v_readlane_b32 s14, v1, 63
        0x900F_810E, // s_lshr_b32 s15, s14, 1
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD760_0010, 0x0201_7F01, // v_readlane_b32 s16, v1, 63
        0x7E04_0C0F, // v_cvt_f32_u32_e32 v2, s15
        0x7E06_0C10, // v_cvt_f32_u32_e32 v3, s16
        0x1004_04FF, 0x3B80_8081, // v_mul_f32_e32 v2, 1/255, v2
        0x1006_06FF, 0x3B80_8081, // v_mul_f32_e32 v3, 1/255, v3
        0x7E08_0280, // v_mov_b32_e32 v4, 0
        0x7E0A_02F2, // v_mov_b32_e32 v5, 1.0
        0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let (vs, ps) = (translate(HwStage::Vs, &SCREEN_TRIANGLE), translate(HwStage::Ps, &pixel));
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let mut t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "wave maximum") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    // Cover both full and partial waves. The 6x2 scissor covers three quads, so
    // the console's fixed lane 63 cannot hold a rasterized fragment.
    for [width, height] in [[8, 8], [6, 2], [2, 2]] {
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.set_scissor(Some([0, 0, width, height]));
        list.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
        let mut pixels = [0; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
        for y in 0..height as usize {
            for x in 0..width as usize {
                let at = (y * 8 + x) * 4;
                assert_eq!(pixels[at..at + 4], [19, 39, 0, 255], "pixel ({x}, {y}) in {width}x{height}");
            }
        }
    }
}

/// Quad permutations drawn: each pixel writes its quad lane `q` (lane index AND 3) and the
/// value `v_mov_b32_dpp quad_perm` reads for it, as unorm bytes. The second byte must be the
/// pattern's choice for `q` for the identity, a broadcast, the three swaps and a pattern with no
/// single quad operation. Run it with `BAREMETAL_SHADER_OPT` unset and set to 128: both
/// lowerings must draw the same bytes (`emit/lower/shader_opt.rs`).
#[test]
fn quad_permutations_read_the_lane_their_pattern_names_on_the_gpu() {
    let pixel = |pattern: u32| {
        [
            0xD765_0000, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD766_0000, 0x0002_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
            0x3600_0083, // v_and_b32_e32 v0, 3, v0
            0x7E02_02FA, 0xFF00_0000 | pattern << 8, // v_mov_b32_dpp v1, v0 quad_perm:<pattern>
            0x7E04_0D00, // v_cvt_f32_u32_e32 v2, v0
            0x7E06_0D01, // v_cvt_f32_u32_e32 v3, v1
            0x1004_04FF, 0x3B80_8081, // v_mul_f32_e32 v2, 1/255, v2
            0x1006_06FF, 0x3B80_8081, // v_mul_f32_e32 v3, 1/255, v3
            0x7E08_0280, // v_mov_b32_e32 v4, 0
            0x7E0A_02F2, // v_mov_b32_e32 v5, 1.0
            0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ]
    };
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let vs = translate(HwStage::Vs, &SCREEN_TRIANGLE);
    // The identity, a broadcast of lane 2, across X, across Y, across the diagonal, [1,1,3,3].
    let patterns = [0xE4u32, 0xAA, 0xB1, 0x4E, 0x1B, 0xF5];
    let pss: Vec<_> = patterns.iter().map(|&p| translate(HwStage::Ps, &pixel(p))).collect();
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let mut t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
    for (&pattern, ps) in patterns.iter().zip(&pss) {
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, "quad permutation") else {
            panic!("{pattern:#04x}: {:?}", t.shaders);
        };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
        let mut pixels = [0; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
        let lanes: std::collections::BTreeSet<u8> = pixels.chunks(4).map(|p| p[0]).collect();
        assert_eq!(lanes, (0..4).collect(), "{pattern:#04x}: every quad lane drew: {pixels:?}");
        for p in pixels.chunks(4) {
            let want = (pattern >> (2 * u32::from(p[0])) & 3) as u8;
            assert_eq!(p, [p[0], want, 0, 255], "{pattern:#04x}: quad lane {} reads lane {want}", p[0]);
        }
    }
}

/// A 32-lane pixel program moving a compare's mask and a float in one `s_mov_b64`, either way
/// round (issue #12): each dword is its own register, so the masks select and the floats scale
/// as on the console. Drawn (1.0, 0.5, 0.25, 1.0); the
/// program was refused before. Lowering test:
/// `baremetal-shader`'s `gfx_refusal_tests::a_32_lane_pixel_program_moving_a_mask_and_data_at_once_translates`.
#[test]
fn a_32_lane_pixel_program_moving_a_mask_and_data_at_once_is_drawn() {
    let pixel = [
        0xBE89_037E, // s_mov_b32 s9, exec_lo (a 32-lane program)
        0x7E00_0289, // v_mov_b32_e32 v0, 9
        0xD4C1_0004, 0x0002_0085, // v_cmp_lt_u32_e64 s4, 5, v0 (every lane)
        0xBE85_03F0, // s_mov_b32 s5, 0.5
        0xBE86_0404, // s_mov_b64 s[6:7], s[4:5]: mask low, data high
        0xD4C4_000B, 0x0002_0085, // v_cmp_gt_u32_e64 s11, 5, v0 (no lane)
        0xBE8A_03FF, 0x3E80_0000, // s_mov_b32 s10, 0.25
        0xBE8C_040A, // s_mov_b64 s[12:13], s[10:11]: data low, mask high
        0xD501_0001, 0x0019_E480, // v_cndmask_b32_e64 v1, 0, 1.0, s6: 1.0
        0x1004_0207, // v_mul_f32_e32 v2, s7, v1: 0.5
        0xD501_0003, 0x0035_E480, // v_cndmask_b32_e64 v3, 0, 1.0, s13: 0
        0x0606_060C, // v_add_f32_e32 v3, s12, v3: 0.25
        0x7E08_02F2, // v_mov_b32_e32 v4, 1.0
        0xF800_180F, 0x0403_0201, // exp mrt0 v1, v2, v3, v4 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let (vs, ps) = (translate(HwStage::Vs, &SCREEN_TRIANGLE), translate(HwStage::Ps, &pixel));
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let mut t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "mask and data") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    assert!(pixels.chunks(4).all(|p| p == [255, 128, 64, 255]), "{pixels:?}");
}

/// A wave64 pixel program's compare mask copied into VCC half by half, the high dword swapped in
/// by three `s_xor_b32` and the low one moved (issue #12): VCC is the compare's mask and selects
/// in every lane. Drawn (1.0, 0.5, 0.5, 1.0); the program was refused as "an opaque lane mask"
/// before. (Pixel programs run as 32-lane host waves whatever the console's wave size, so this
/// checks that VCC is the compare's mask, not how a console wave's upper 32 lanes read it.) Lowering test:
/// `baremetal-shader`'s `gfx_refusal_tests::a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_translates`.
#[test]
fn a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_is_drawn() {
    let pixel = [
        0xBE8A_047E, // s_mov_b64 s[10:11], exec (a wave64 program)
        0x7E00_0289, // v_mov_b32_e32 v0, 9
        0xD4C1_0004, 0x0002_0085, // v_cmp_lt_u32_e64 s[4:5], 5, v0 (every lane)
        0xBEEB_0380, // s_mov_b32 vcc_hi, 0
        0x896B_056B, // s_xor_b32 vcc_hi, vcc_hi, s5
        0x8905_056B, // s_xor_b32 s5, vcc_hi, s5
        0x896B_056B, // s_xor_b32 vcc_hi, vcc_hi, s5
        0xBEEA_0304, // s_mov_b32 vcc_lo, s4
        0x7E04_02F2, // v_mov_b32_e32 v2, 1.0
        0x0202_0480, // v_cndmask_b32_e32 v1, 0, v2, vcc: 1.0
        0x7E06_02F0, // v_mov_b32_e32 v3, 0.5
        0xF800_180F, 0x0103_0301, // exp mrt0 v1, v3, v3, v1 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let (vs, ps) = (translate(HwStage::Vs, &SCREEN_TRIANGLE), translate(HwStage::Ps, &pixel));
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let mut t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "mask swapped into vcc") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    assert!(pixels.chunks(4).all(|p| p == [255, 128, 128, 255]), "{pixels:?}");
}

/// A guessed vertex shader reads its positions through a buffer descriptor built around the address
/// in its root constants: the page table is bound for the vertex stage. Read as zeros (no table),
/// the triangle would have no area and nothing would be drawn.
#[test]
fn guessed_vertex_buffer_reads_the_pool() {
    let vertex = [
        0x8004_9000, // s_add_u32 s4, s0, 16
        0x8205_8080, // s_addc_u32 s5, 0, 0
        0x8805_FF05, 0x0008_0000, // s_or_b32 s5, s5, 0x80000 (stride 8)
        0xBE86_0383, // s_mov_b32 s6, 3
        0xBE87_03FF, 0x0001_4FAC, // s_mov_b32 s7, 0x14fac
        0xE034_2000, 0x8001_0100, // buffer_load_dwordx2 v[1:2], v0, s[4:7], 0 idxen
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
        0xBF81_0000, // s_endpgm
    ];
    let pixel = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32], meta: &[u8]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
        shaders::translate(&c).unwrap()
    };
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0.
    let vs = translate(HwStage::Vs, &vertex, &meta);
    assert!(vs.memory && !vs.memory_writes);
    let ps = translate(HwStage::Ps, &pixel, &[0; 0x10]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    // VA_B + 16: a triangle over the whole target.
    f.put(16, &[-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0]);

    let state = Graphics::guess_base()
        .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "computed vertex") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.set_graphics_root_constants(0, &[VA_B as u32]);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    for p in pixels.chunks(4) {
        assert_eq!(p, [255, 128, 128, 255]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A vertex shader fetching its positions through a root SRV (the title's vertex fetch)
/// reads them at the title's addresses across two title pages that are not next to each other in
/// the pool: the first vertex at the end of one 64 KiB page, the others at the start of the next,
/// which the title mapped elsewhere in the pool (pages mapped in descending pool order). A view of
/// the pool from the root address on read the pool's own next bytes there (the canary): the
/// triangle had no area and nothing was drawn.
#[test]
fn a_vertex_root_view_follows_the_title_across_pages_apart_in_the_pool() {
    let vertex = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0x8805_FF01, 0x0008_0000, // s_or_b32 s5, s1, 0x80000 (stride 8)
        0xBE86_03C1, // s_mov_b32 s6, -1 (no record limit, as the title builds them)
        0xBE87_03FF, 0x0001_4FAC, // s_mov_b32 s7, 0x14fac
        0xE034_2000, 0x8001_0100, // buffer_load_dwordx2 v[1:2], v0, s[4:7], 0 idxen
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
        0xBF81_0000, // s_endpgm
    ];
    let pixel = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32], meta: &[u8]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
        shaders::translate(&c).unwrap()
    };
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x15] = 1; // A root SRV (kind 0, root descriptor) in slot 0, user data 0-1.
    let vs = translate(HwStage::Vs, &vertex, &meta);
    let ps = translate(HwStage::Ps, &pixel, &[0; 0x10]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    // Two title pages, at pool offsets 0x4_0000 and 0x8_0000: the pool after the first is canary.
    const VA_C: u64 = 0x7100_0000;
    t.host.memory().mapped(VA_C as usize, 0x1_0000, &f.info, 0x4_0000);
    t.host.memory().mapped(VA_C as usize + 0x1_0000, 0x1_0000, &f.info, 0x8_0000);
    // A triangle over the whole target: its first vertex in the first page, the others in the next.
    f.put(0x4_FFF8, &[-1.0f32, -1.0]);
    f.put(0x8_0000, &[3.0f32, -1.0, -1.0, 3.0]);

    let state = Graphics::guess_base()
        .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "root view vertex") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.set_graphics_root_view(0, VA_C + 0xFFF8);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    for p in pixels.chunks(4) {
        assert_eq!(p, [255, 128, 128, 255]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// One access whose dwords straddle two title pages mapped apart in the pool: a vertex's x ends the
/// first page and its y starts the next (a raw `offen` load, as the mesh programs read positions).
#[test]
fn a_vertex_fetch_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it() {
    let vertex = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0x8805_FF01, 0x0008_0000, // s_or_b32 s5, s1, 0x80000 (stride 8)
        0xBE86_03C1, // s_mov_b32 s6, -1
        0xBE87_03FF, 0x0001_4FAC, // s_mov_b32 s7, 0x14fac
        0x3400_0083, // v_lshlrev_b32 v0, 3, v0 (the vertex's byte offset)
        0xE034_1000, 0x8001_0100, // buffer_load_dwordx2 v[1:2], v0, s[4:7], 0 offen
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
        0xBF81_0000, // s_endpgm
    ];
    let pixel = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32], meta: &[u8]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
        shaders::translate(&c).unwrap()
    };
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x15] = 1; // A root SRV (kind 0, root descriptor) in slot 0, user data 0-1.
    let vs = translate(HwStage::Vs, &vertex, &meta);
    let ps = translate(HwStage::Ps, &pixel, &[0; 0x10]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const VA_C: u64 = 0x7100_0000;
    t.host.memory().mapped(VA_C as usize, 0x1_0000, &f.info, 0x4_0000);
    t.host.memory().mapped(VA_C as usize + 0x1_0000, 0x1_0000, &f.info, 0x8_0000);
    // Vertex 1's x is the first page's last dword and its y the next page's first. Read from the
    // pool after the first page (the canary, -3.7e28), that y leaves the target almost empty.
    f.put(0x4_FFF4, &[-1.0f32, -1.0, 3.0]);
    f.put(0x8_0000, &[-1.0f32, -1.0, 3.0]);

    let state = Graphics::guess_base()
        .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "straddling vertex") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.set_graphics_root_view(0, VA_C + 0xFFF4);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    for p in pixels.chunks(4) {
        assert_eq!(p, [255, 128, 128, 255]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// `buffer_load_dwordx2` through a root view whose second 64 KiB title page sits at pool offset 0:
/// `o2 < 4 * (count - 1)` used to underflow `base = o2 - last` to `0xFFFF_FFFC`, which Metal's
/// 64-bit bounds check rejected as out of range so the dwords on the second page read as 0.
#[test]
fn a_vertex_fetch_straddling_into_pool_offset_zero_reads_each_dword_where_the_title_has_it() {
    let vertex = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0301, // s_mov_b32 s5, s1
        0xBE86_03FF, 0xFFFF_FFFF, // s_mov_b32 s6, 0xffffffff
        0xBE87_03FF, 0x0001_4FAC, // s_mov_b32 s7, 0x14fac
        0x3400_0083, // v_lshlrev_b32 v0, 3, v0 (the vertex's byte offset)
        0xE034_1000, 0x8001_0100, // buffer_load_dwordx2 v[1:2], v0, s[4:7], 0 offen
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
        0xBF81_0000, // s_endpgm
    ];
    let pixel = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let translate = |stage, words: &[u32], meta: &[u8]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
        shaders::translate(&c).unwrap()
    };
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x15] = 1;
    let vs = translate(HwStage::Vs, &vertex, &meta);
    let ps = translate(HwStage::Ps, &pixel, &[0; 0x10]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const VA_C: u64 = 0x7100_0000;
    t.host.memory().mapped(VA_C as usize, 0x1_0000, &f.info, 0x4_0000);
    t.host.memory().mapped(VA_C as usize + 0x1_0000, 0x1_0000, &f.info, 0);
    f.put(0x4_FFF4, &[-1.0f32, -1.0, 3.0]);
    f.put(0, &[-1.0f32, -1.0, 3.0]);

    let state = Graphics::guess_base()
        .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "straddling vertex zero") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.set_graphics_root_view(0, VA_C + 0xFFF4);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut pixels, 8 * 4, 0);
    for p in pixels.chunks(4) {
        assert_eq!(p, [255, 128, 128, 255]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// Title pages at `SPLIT` and the next, mapped at pool offsets 0x4_0000 and 0x8_0000 (apart, as
/// the title maps them); an access of 4 dwords at `SPLIT + 0xFFF8` has 2 in each.
const SPLIT: u64 = 0x7100_0000;
const STRADDLE: u64 = SPLIT + 0xFFF8;
const FOUR: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

fn split_pages(t: &Title<Metal>, f: &Fixture) {
    t.host.memory().mapped(SPLIT as usize, 0x1_0000, &f.info, 0x4_0000);
    t.host.memory().mapped(SPLIT as usize + 0x1_0000, 0x1_0000, &f.info, 0x8_0000);
}

/// `cs` run once, `s[0:1]` = `VA_A`, `s[2:3]` = `STRADDLE` and, with a root view, that view at
/// `STRADDLE`.
fn run_straddling(t: &mut Title<Metal>, cs: &HostShader, view: bool) {
    let Pipe::Compute(pso) = t.compute_pipe(cs, "straddle") else {
        panic!("not made: {:?}", t.shaders)
    };
    let [a, b] = halves(VA_A);
    let [c, d] = halves(STRADDLE);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[a, b, c, d]);
    if view {
        l.set_compute_root_view(1, STRADDLE);
    }
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A load of `FOUR` straddling the pages, stored by every lane at `VA_A + 16 * lane`.
fn check_straddling_load(cs: &HostShader, view: bool) {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    split_pages(&t, &f);
    f.put(0x4_FFF8, &FOUR[..2]);
    f.put(0x8_0000, &FOUR[2..]);
    run_straddling(&mut t, cs, view);
    let want: Vec<u32> = FOUR.map(f32::to_bits).repeat(64);
    // Before, the last two read the pool after the first page: the canary.
    assert_eq!(f.get(0x2_0000, 256), want);
}

/// A store of `FOUR` straddling the pages: 2 dwords at the end of the first, 2 at the start of
/// the next, and nothing in the pool after the first page (another title page, or none).
fn check_straddling_store(cs: &HostShader, view: bool) {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    split_pages(&t, &f);
    run_straddling(&mut t, cs, view);
    let [a, b, c, d] = FOUR.map(f32::to_bits);
    assert_eq!(f.get(0x4_FFF0, 4), [CANARY, CANARY, a, b]);
    assert_eq!(f.get(0x8_0000, 3), [c, d, CANARY]);
    assert_eq!(f.get(0x5_0000, 2), [CANARY; 2], "written past the first page in the pool");
}

/// `global_load_dwordx4` straddling two title pages apart in the pool.
#[test]
fn a_global_load_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it() {
    const LOAD: &[u32] = &[
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0xDC38_8000, 0x0202_0006, // global_load_dwordx4 v[2:5], v6, s[2:3]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    check_straddling_load(&shader(LOAD, 4), false);
}

/// `global_store_dwordx4` straddling two title pages apart in the pool.
#[test]
fn a_global_store_straddling_title_pages_apart_in_the_pool_writes_each_dword_where_the_title_has_it() {
    const STORE: &[u32] = &[
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_02F4, // v_mov_b32 v3, 2.0
        0x7E08_02FF, 0x4040_0000, // v_mov_b32 v4, 3.0
        0x7E0A_02F6, // v_mov_b32 v5, 4.0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0xDC78_8000, 0x0002_0206, // global_store_dwordx4 v6, v[2:5], s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    check_straddling_store(&shader(STORE, 4), false);
}

/// `s_load_dwordx4` straddling two title pages apart in the pool.
#[test]
fn a_scalar_load_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it() {
    const LOAD: &[u32] = &[
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0xF408_0101, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0x0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_0204, // v_mov_b32 v2, s4
        0x7E06_0205, // v_mov_b32 v3, s5
        0x7E08_0206, // v_mov_b32 v4, s6
        0x7E0A_0207, // v_mov_b32 v5, s7
        0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    check_straddling_load(&shader(LOAD, 4), false);
}

/// The descriptor `s[8:11]` around the root view in `s[4:5]`: no record limit, raw.
macro_rules! root_descriptor {
    () => {
        [
            0xBE88_0304, // s_mov_b32 s8, s4
            0xBE89_0305, // s_mov_b32 s9, s5
            0xBE8A_03C1, // s_mov_b32 s10, -1
            0xBE8B_03FF, 0x0001_4FAC, // s_mov_b32 s11, 0x14fac
        ]
    };
}

#[test]
fn compute_hazards_resolve_the_translated_root_uav_from_prepared_user_data() {
    use crate::native::list::{Binding, StageHeapElem};
    use baremetal_backend::backend::RootArgs;

    let store = [
        &root_descriptor!()[..],
        &[
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0xE070_0000, 0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    let shader = translate_root_view(&store, ResourceType::Uav);
    let mut access = Binding::of(&shader).heap_access;
    assert!(!access.unbounded && !shader.memory);
    let [StageHeapElem::RootPair { dword, writes: true }] = access.bounded.as_slice() else {
        panic!("{:?}", access.bounded);
    };
    let mut root = RootArgs::default();
    let block = root.zeroed_dwords(shader.user_data_dwords() as usize);
    root.set_dword(block, *dword as usize, 53);
    assert_eq!(access.bound_root_pairs(&root), Some(vec![(53, true)]));
    assert_eq!(access.bound_root_pairs(&RootArgs::default()), None);
    access.bounded.push(StageHeapElem::Pairs { writes: true });
    assert_eq!(access.bound_root_pairs(&root), None);
}

/// `s_buffer_load_dwordx4` through a root view, straddling two title pages apart in the pool.
#[test]
fn a_scalar_buffer_load_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it() {
    let load = [
        &[0x3402_0084][..], // v_lshlrev_b32 v1, 4, v0
        &root_descriptor!(),
        &[
            0xF428_0304, 0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[8:11], 0x0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E04_020C, // v_mov_b32 v2, s12
            0x7E06_020D, // v_mov_b32 v3, s13
            0x7E08_020E, // v_mov_b32 v4, s14
            0x7E0A_020F, // v_mov_b32 v5, s15
            0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    check_straddling_load(&translate_root_view(&load, ResourceType::Srv), true);
}

/// `tbuffer_load_format_xyzw` (32_32_32_32_FLOAT) through a root view, straddling two title
/// pages apart in the pool.
#[test]
fn a_typed_format_load_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it() {
    let load = [
        &[
            0x3402_0084, // v_lshlrev_b32 v1, 4, v0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ][..],
        &root_descriptor!(),
        &[
            0xEA6B_1000, 0x8002_0206, // tbuffer_load_format_xyzw v[2:5], v6, s[8:11], 0 offen
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    check_straddling_load(&translate_root_view(&load, ResourceType::Srv), true);
}

/// `buffer_load_dwordx4` through a root SRV straddling onto pool offset 0 at every split (1, 2 or
/// 3 dwords on the second page).
#[test]
fn a_root_buffer_load_dwordx4_straddling_into_pool_offset_zero_reads_each_dword() {
    let load = [
        &[
            0x3402_0084, // v_lshlrev_b32 v1, 4, v0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ][..],
        &root_descriptor!(),
        &[
            0xE038_1000, 0x8002_0206, // buffer_load_dwordx4 v[2:5], v6, s[8:11], 0 offen
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    let cs = translate_root_view(&load, ResourceType::Srv);
    for on_first in [1usize, 2, 3] {
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        t.host.memory().mapped(SPLIT as usize, 0x1_0000, &f.info, 0x4_0000);
        t.host.memory().mapped(SPLIT as usize + 0x1_0000, 0x1_0000, &f.info, 0);
        let at = SPLIT + 0x1_0000 - (on_first as u64) * 4;
        f.put(0x5_0000 - on_first * 4, &FOUR[..on_first]);
        f.put(0, &FOUR[on_first..]);
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "straddle zero") else {
            panic!("not made: {:?}", t.shaders)
        };
        let [a, b] = halves(VA_A);
        let [c, d] = halves(at);
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[a, b, c, d]);
        l.set_compute_root_view(1, at);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let want: Vec<u32> = FOUR.map(f32::to_bits).repeat(64);
        assert_eq!(f.get(0x2_0000, 256), want, "on_first={on_first}");
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    }
}

/// `buffer_store_dwordx4` through a root UAV, straddling two title pages apart in the pool.
#[test]
fn a_buffer_store_straddling_title_pages_apart_in_the_pool_writes_each_dword_where_the_title_has_it() {
    let store = [
        &[
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0x7E06_02F4, // v_mov_b32 v3, 2.0
            0x7E08_02FF, 0x4040_0000, // v_mov_b32 v4, 3.0
            0x7E0A_02F6, // v_mov_b32 v5, 4.0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ][..],
        &root_descriptor!(),
        &[
            0xE078_1000, 0x8002_0206, // buffer_store_dwordx4 v[2:5], v6, s[8:11], 0 offen
            // global_store_dword v6, v2, s[0:1]: a program using title memory reads its root
            // views through the page table (compute programs that do not keep host views).
            0xDC70_8000, 0x0000_0206,
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    check_straddling_store(&translate_root_view(&store, ResourceType::Uav), true);
}

/// A half at `SPLIT + 0xFFFF`, the first page's last byte (0x44) and the next page's first (0x85),
/// read unsigned and signed into `v2` and `v3` by `load` and stored by every lane at
/// `VA_A + 8 * lane` (#5). Before, the high byte was read from the pool after the first page.
fn check_straddling_half_load(cs: &HostShader, view: bool) {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    split_pages(&t, &f);
    f.put(0x4_FFFF, &[0x44u8]);
    f.put(0x8_0000, &[0x85u8]);
    run_straddling(&mut t, cs, view);
    assert_eq!(f.get(0x2_0000, 128), [0x8544, 0xFFFF_8544].repeat(64));
}

/// `v_lshlrev_b32 v1, 3, v0; v_mov_b32 v6, 0` before, and the store of `v[2:3]` after, `load`.
fn half_load_program(load: &[u32], view: bool) -> Vec<u32> {
    [
        &[0x3402_0083, 0x7E0C_0280][..],
        if view { &root_descriptor!()[..] } else { &[] },
        load,
        &[
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xDC74_8000, 0x0000_0201, // global_store_dwordx2 v1, v[2:3], s[0:1]
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat()
}

/// `global_load_ushort`/`sshort` of a half straddling two title pages apart in the pool.
#[test]
fn a_global_half_load_straddling_title_pages_apart_in_the_pool_reads_its_high_byte_where_the_title_has_it() {
    let load = half_load_program(
        &[
            0xDC28_8007, 0x0202_0006, // global_load_ushort v2, v6, s[2:3] offset:7
            0xDC2C_8007, 0x0302_0006, // global_load_sshort v3, v6, s[2:3] offset:7
        ],
        false,
    );
    check_straddling_half_load(&shader(&load, 4), false);
}

/// `buffer_load_ushort`/`sshort` through a root view, straddling two title pages apart in the pool.
#[test]
fn a_buffer_half_load_straddling_title_pages_apart_in_the_pool_reads_its_high_byte_where_the_title_has_it() {
    let load = half_load_program(
        &[
            0xE028_1007, 0x8002_0206, // buffer_load_ushort v2, v6, s[8:11], 0 offen offset:7
            0xE02C_1007, 0x8002_0306, // buffer_load_sshort v3, v6, s[8:11], 0 offen offset:7
        ],
        true,
    );
    check_straddling_half_load(&translate_root_view(&load, ResourceType::Srv), true);
}

/// `tbuffer_load_format_x` of 16_UINT and 16_SINT through a root view, straddling two title pages
/// apart in the pool.
#[test]
fn a_typed_half_load_straddling_title_pages_apart_in_the_pool_reads_its_high_byte_where_the_title_has_it() {
    let load = half_load_program(
        &[
            0xE858_1007, 0x8002_0206, // tbuffer_load_format_x v2, v6, s[8:11], 0 format:[BUF_FMT_16_UINT] offen offset:7
            0xE860_1007, 0x8002_0306, // tbuffer_load_format_x v3, v6, s[8:11], 0 format:[BUF_FMT_16_SINT] offen offset:7
        ],
        true,
    );
    check_straddling_half_load(&translate_root_view(&load, ResourceType::Srv), true);
}

/// `buffer_store_short` of 0x8544 through a root UAV, straddling two title pages apart in the
/// pool: its low byte ends the first page, its high byte starts the next, and the bytes around
/// them and the pool after the first page are left alone (#5).
#[test]
fn a_buffer_half_store_straddling_title_pages_apart_in_the_pool_writes_its_high_byte_where_the_title_has_it() {
    let store = [
        &[
            0x7E04_02FF, 0x0000_8544, // v_mov_b32 v2, 0x8544
            0x7E0C_0280, // v_mov_b32 v6, 0
        ][..],
        &root_descriptor!(),
        &[
            0xE068_1007, 0x8002_0206, // buffer_store_short v2, v6, s[8:11], 0 offen offset:7
            // global_store_dword v6, v2, s[0:1]: a program using title memory reads its root
            // views through the page table.
            0xDC70_8000, 0x0000_0206,
            0xBF81_0000, // s_endpgm
        ],
    ]
    .concat();
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    split_pages(&t, &f);
    run_straddling(&mut t, &translate_root_view(&store, ResourceType::Uav), true);
    assert_eq!(f.get(0x4_FFFC, 1), [0x44EE_EEEE]);
    assert_eq!(f.get(0x8_0000, 1), [0xEEEE_EE85]);
    assert_eq!(f.get(0x5_0000, 1), [CANARY], "written past the first page in the pool");
}

/// `buffer_store_short` of 0x8544 through a root UAV at byte offsets 0 to 3 of the first page's
/// last two dwords (one page): its two bytes land there and only there, at 3 across the dwords.
#[test]
fn a_buffer_half_store_at_each_byte_of_a_dword_writes_its_two_bytes() {
    for k in 0..4u32 {
        let store = [
            &[
                0x7E04_02FF, 0x0000_8544, // v_mov_b32 v2, 0x8544
                0x7E0C_0280, // v_mov_b32 v6, 0
            ][..],
            &root_descriptor!(),
            &[
                0xE068_1000 | k, 0x8002_0206, // buffer_store_short v2, v6, s[8:11], 0 offen offset:k
                0xDC70_8000, 0x0000_0206, // global_store_dword v6, v2, s[0:1]
                0xBF81_0000, // s_endpgm
            ],
        ]
        .concat();
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        split_pages(&t, &f);
        run_straddling(&mut t, &translate_root_view(&store, ResourceType::Uav), true);
        let mut want = [0xEEu8; 8];
        want[k as usize] = 0x44;
        want[k as usize + 1] = 0x85;
        let want = [
            u32::from_le_bytes(want[..4].try_into().unwrap()),
            u32::from_le_bytes(want[4..].try_into().unwrap()),
        ];
        assert_eq!(f.get(0x4_FFF8, 2), want, "at byte {k}");
    }
}

/// The table follows the title's maps: the same dispatch, the same title addresses, after the title
/// mapped the pages somewhere else.
#[test]
fn the_table_follows_remaps_and_a_title_heap_serves_as_well() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(COMPUTED, 4);
    prepare_computed(&f, 0x2_0000, 0x6_0000);
    let [a, b] = halves(VA_A);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], true);
    check_computed(&f, 0x2_0000, 0x6_0000);

    // VA_A now shows the pool from 0x4_0000: source at 0x4_0000, destination at 0x8_0000.
    t.host.memory().mapped(VA_A as usize, 0x8_0000, &f.info, 0x4_0000);
    f.put(0, &[CANARY; POOL / 4]);
    prepare_computed(&f, 0x4_0000, 0x8_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], true);
    check_computed(&f, 0x4_0000, 0x8_0000);
    // The old destination was left alone.
    assert_eq!(f.get(0x6_0000, 64), [CANARY; 64]);
    assert_eq!(t.shaders.pipelines, 1);
}

/// Work the GPU has not run yet reads the page table it was submitted with, however often the pool
/// table changes meanwhile: a dispatch waits for a fence while the title moves a view twelve times,
/// with a dispatch (and so a new table) each time. The host freed a table eight rebuilds after it
/// was replaced, so the waiting dispatch read freed memory, or a later table's words in it, and
/// wrote wherever those sent it (the title's first world frame: its BVH builder's empty
/// nodes over streamed resources, with a compute queue held for seconds).
#[test]
fn a_page_table_lasts_until_the_gpu_ran_the_work_submitted_with_it() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(COMPUTED, 4);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "addr") else {
        panic!("not made: {:?}", t.shaders)
    };
    prepare_computed(&f, 0x2_0000, 0x6_0000);
    let [a, b] = halves(VA_A);
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut waiting = NativeList::default();
    waiting.set_compute_pipeline(&pso);
    waiting.set_compute_root_constants(0, &[a, b, c, d]);
    waiting.dispatch(1, 1, 1).unwrap();
    use baremetal_metal::backend::ComputeBackend;
    let backend = &t.host.backend;
    let (q, gate, done) = (backend.create_queue().unwrap(), std::rc::Rc::new(backend.create_fence(0).unwrap()), backend.create_fence(0).unwrap());
    t.host.execute(&q, &[&waiting], &[(&gate, 1)], &[(&done, 1)]).unwrap();

    // Dispatches of memory no pool shows (nothing written), each after VA_A moved in the pool.
    let [e, g] = halves(0x55_0000_0000);
    for k in 0..12 {
        let offset = if k % 2 == 0 { 0x4_0000 } else { 0 };
        t.host.memory().mapped(VA_A as usize, 0x8_0000, &f.info, offset);
        dispatch(&mut t, &cs, &[e, g, e, g], false);
    }
    t.host.backend.signal(&gate, 1);
    assert!(t.host.backend.wait(&done, 1, 10_000), "GPU did not finish");
    check_computed(&f, 0x2_0000, 0x6_0000);
}

/// A described pipeline (a stream's: not a guessed one, not a mesh one) whose vertex and pixel
/// programs of `baremetal_shader::native::synthetic::memory_pair`, translated as the host
/// translates, both read title memory through the page table, and its picture when the address in
/// both stages' root constants is `VA_A`.
fn described_memory_pipe(t: &mut Title<Metal>) -> (std::rc::Rc<<Metal as baremetal_backend::resources::GraphicsBackend>::RenderPipeline>, Option<std::rc::Rc<crate::native::list::Binding>>) {
    let (vertex, pixel) = baremetal_shader::native::synthetic::memory_pair();
    let (vs, ps) = (shaders::translate(&vertex).unwrap(), shaders::translate(&pixel).unwrap());
    assert!(vs.memory && ps.memory && !vs.memory_writes && !ps.memory_writes);
    let state = Graphics::default().with_targets(vec![Format::Rgba8Unorm], None);
    assert!(!state.is_guessed());
    match t.render_pipe(&vs, Some(&ps), &state, "described memory") {
        Pipe::Render(pso, binding) => (pso, binding),
        _ => panic!("{:?}", t.shaders),
    }
}

/// The triangle of [`described_memory_pipe`] over an 8 x 8 target, reading at `VA_A`.
fn described_memory_draw(
    pipe: &(std::rc::Rc<<Metal as baremetal_backend::resources::GraphicsBackend>::RenderPipeline>, Option<std::rc::Rc<crate::native::list::Binding>>),
    color: &std::rc::Rc<<Metal as ResourceBackend>::Texture>,
) -> NativeList<Metal> {
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(color), None);
    list.clear_render_target(color, [0.0; 4]);
    list.set_graphics_pipeline(&pipe.0, Topology::Triangles);
    list.set_graphics_binding(pipe.1.clone());
    list.set_graphics_root_constants(0, &halves(VA_A));
    list.draw_instanced(3, 1, 0, 0).unwrap();
    list
}

/// What [`described_memory_draw`] shows when the three floats at the address are 0, 0, 1 and
/// the dword at +16 is `green`: the third vertex's weight, (x + 0.5) / 16 in column x, as red.
fn check_described_memory(t: &Title<Metal>, color: &std::rc::Rc<<Metal as ResourceBackend>::Texture>, green: u8) {
    let mut pixels = [0; 8 * 8 * 4];
    t.host.backend.read_texture(color, 0, 0, &mut pixels, 8 * 4, 0);
    for (n, p) in pixels.chunks(4).enumerate() {
        let red = ((n % 8) as f32 + 0.5) / 16.0 * 255.0;
        assert!((f32::from(p[0]) - red).abs() <= 1.0 && p[1..] == [green, 0, 255], "pixel {n}: {p:?}, red {red}, green {green}");
    }
}

/// The vertex shader and the pixel shader of a described graphics pipeline read title memory at
/// addresses they compute: the page table is bound for both stages of a render pass, as for a
/// compute pass. The vertex stage reads a float a vertex (interpolated: read as zeros, without
/// the table, red would be 0 everywhere), the pixel stage a dword. The same again after the
/// title mapped the address somewhere else in the pool.
#[test]
fn described_vertex_and_pixel_shaders_read_the_pool() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let pipe = described_memory_pipe(&mut t);
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    f.put(0x2_0000, &[0.0f32, 0.0, 1.0, 0.0]);
    f.put(0x2_0010, &[128u32]);
    super::run(&t.host, &[&described_memory_draw(&pipe, &color)]);
    check_described_memory(&t, &color, 128);
    // VA_A now shows the pool from 0x4_0000.
    t.host.memory().mapped(VA_A as usize, 0x8_0000, &f.info, 0x4_0000);
    f.put(0x4_0000, &[0.0f32, 0.0, 1.0, 0.0]);
    f.put(0x4_0010, &[77u32]);
    super::run(&t.host, &[&described_memory_draw(&pipe, &color)]);
    check_described_memory(&t, &color, 77);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// As for compute work ([`a_page_table_lasts_until_the_gpu_ran_the_work_submitted_with_it`]): a
/// draw the GPU has not run yet reads the page table it was submitted with. It waits for a fence
/// while the title moves the view twelve times, with a draw (and so a new table) each time;
/// then it runs and still reads where its address was when it was submitted.
#[test]
fn a_page_table_lasts_until_the_gpu_ran_the_draw_submitted_with_it() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let pipe = described_memory_pipe(&mut t);
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let (color, other) = (t.host.texture(&desc).unwrap(), t.host.texture(&desc).unwrap());
    f.put(0x2_0000, &[0.0f32, 0.0, 1.0, 0.0]);
    f.put(0x2_0010, &[128u32]);
    let waiting = described_memory_draw(&pipe, &color);
    use baremetal_metal::backend::ComputeBackend;
    let backend = &t.host.backend;
    let (q, gate, done) = (backend.create_queue().unwrap(), std::rc::Rc::new(backend.create_fence(0).unwrap()), backend.create_fence(0).unwrap());
    t.host.execute(&q, &[&waiting], &[(&gate, 1)], &[(&done, 1)]).unwrap();
    // Draws into another target, each after VA_A moved in the pool (to bytes of other values).
    for k in 0..12 {
        let offset = if k % 2 == 0 { 0x4_0000 } else { 0 };
        t.host.memory().mapped(VA_A as usize, 0x8_0000, &f.info, offset);
        f.put(offset, &[0.0f32, 0.0, 1.0, 0.0]);
        f.put(offset + 16, &[10 + k as u32]);
        super::run(&t.host, &[&described_memory_draw(&pipe, &other)]);
        check_described_memory(&t, &other, 10 + k as u8);
    }
    t.host.backend.signal(&gate, 1);
    assert!(t.host.backend.wait(&done, 1, 10_000), "GPU did not finish");
    check_described_memory(&t, &color, 128);
}

/// A released pool's view pair goes to the next pool, and a heap that wrote the old pair (the
/// host's own) writes it again: the same title addresses reach the new pool.
#[test]
fn a_released_pools_pair_serves_the_next_pool() {
    let Some(mut t) = title() else { return };
    let cs = shader(COMPUTED, 4);
    let [a, b] = halves(VA_A);
    let [c, d] = halves(VA_A + 0x4_0000);
    let f = Fixture::new(&t);
    prepare_computed(&f, 0x2_0000, 0x6_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], false);
    check_computed(&f, 0x2_0000, 0x6_0000);
    t.host.memory().pool_released(&f.info);
    drop(f);
    let g = Fixture::with_id(&t, 2);
    prepare_computed(&g, 0x2_0000, 0x6_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], false);
    check_computed(&g, 0x2_0000, 0x6_0000);
}

/// On real Metal hardware with residency sets enabled: releasing a pool whose buffer was held in
/// both a heap's reserved pool-offset pair slots and a descriptor slot whose 12-byte record the
/// title then zeroed removes the pool buffer from the heap's residency set before unmapping, so a
/// subsequent command buffer binding the heap runs cleanly without referencing the unmapped pool.
#[test]
fn released_pool_leaves_metal_heap_residency_set_before_unmap() {
    use baremetal_backend::backend::ComputeBackend;

    let Some(t) = title() else { return };
    let f = Fixture::new(&t);
    let mut records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();

    // Put `f`'s pool into BOTH the reserved pair slots and slot 0, then commit the heap on Metal.
    let _ = t.host.memory_table(&heap).unwrap();
    t.host.write_pairs(&heap).unwrap();
    crate::descriptor::record(start, crate::descriptor::View::Constant(VA_A, 64));
    assert!(t.host.mirror(start).unwrap());

    let queue = t.host.backend.create_queue().unwrap();
    let done = t.host.backend.create_fence(0).unwrap();
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    t.host.execute(&queue, &[&l], &[], &[(&done, 1)]).unwrap();
    assert!(t.host.backend.wait(&done, 1, 10_000));

    let before_buffers = t
        .host
        .backend
        .heap_allocations(&heap.heap, &[])
        .map(|a| a.into_iter().filter(|x| !x.texture).count());

    // Zero slot 0's record bytes (so `follow_title_pages`'s `mirror` returns `Ok(false)`) and
    // release the pool.
    records[0..3].fill(0);
    t.host.memory().pool_released(&f.info);
    let mut l2 = NativeList::default();
    l2.set_heaps(Some(&heap), None);
    t.host.execute(&queue, &[&l2], &[], &[(&done, 2)]).unwrap();
    assert!(t.host.backend.wait(&done, 2, 10_000));

    let after_buffers = t
        .host
        .backend
        .heap_allocations(&heap.heap, &[])
        .map(|a| a.into_iter().filter(|x| !x.texture).count());
    if let (Some(before), Some(after)) = (before_buffers, after_buffers) {
        assert!(
            after < before,
            "released pool buffer must be removed from heap residency set (before={before}, after={after})"
        );
    }
    // Now unmap `f` and submit another command buffer binding `heap`: must succeed cleanly.
    drop(f);
    let mut l3 = NativeList::default();
    l3.set_heaps(Some(&heap), None);
    t.host.execute(&queue, &[&l3], &[], &[(&done, 3)]).unwrap();
    assert!(t.host.backend.wait(&done, 3, 10_000));
    drop(records);
}

/// Memory no pool shows reads as zero and its writes are dropped, in a page past a mapping, in a
/// 256 MiB region with no mapping at all and in the pool's own range below it; none of it lands in
/// the pool where a naive offset from the mapping would put it.
#[test]
fn memory_no_pool_shows_reads_zero_and_drops_writes() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(MISSES, 6);
    assert!(cs.memory && !cs.memory_writes);
    // dst is mapped; src and the store target are the page after the mapping (pool 0xA_0000 if the
    // mapping went on) and a region of its own.
    for (src, wild) in [(VA_A + 0x8_0000, VA_A + 0x9_0000), (0x55_0000_0040, 0x7F_FFFF_0000)] {
        f.put(0, &[CANARY; POOL / 4]);
        let [a, b] = halves(src);
        let [c, d] = halves(VA_A + 0x4_0000);
        let [e, g] = halves(wild);
        dispatch(&mut t, &cs, &[a, b, c, d, e, g], false);
        assert_eq!(f.get(0x6_0000, 64), [0x55; 64]);
        // Everything but the 64 words stored is as it was.
        assert_eq!(f.get(0x6_0100, 64), [CANARY; 64]);
        assert_eq!(f.get(0xA_0000, 64), [CANARY; 64]);
        assert_eq!(f.get(0xB_0000, 64), [CANARY; 64]);
        assert_eq!(f.get(0, 64), [CANARY; 64]);
    }
}

/// Shaders the translator marks pages in (translated without the host's option) are refused, not
/// run with a bitmap nobody binds.
#[test]
fn a_shader_that_marks_pages_is_refused() {
    let Some(mut t) = title() else { return };
    let mut cs = shader(COMPUTED, 4);
    cs.memory_writes = true;
    assert!(matches!(t.compute_pipe(&cs, "marking"), Pipe::Refused(_)));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.contains("marks the pages")));
}

/// `zero_copy_memory` is what removes the bitmap and its atomics; D3D12's translation has both.
#[test]
fn only_the_zero_copy_option_drops_the_page_marks() {
    let d3d12 = translate(COMPUTED, 4, baremetal_shader::emit::Options::default());
    assert!(d3d12.memory && d3d12.memory_writes);
    let host = shader(COMPUTED, 4);
    assert!(host.memory && !host.memory_writes);
    assert_ne!(d3d12.dxil, host.dxil);
}

#[test]
fn a_wave64_mask_joined_with_data_takes_each_lanes_bit_on_the_gpu() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = shader(MASK_DATA_JOIN, 2);
    dispatch(&mut t, &cs, &halves(VA_A), false);
    let want: Vec<u32> = (0..64).map(|lane| u32::from(lane < 36)).collect();
    assert_eq!(f.get(0x2_0000, 64), want);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// LDS by M0 and by lane (RDNA2 ISA 12.13): 20 of 32 lanes `ds_append` twice to the dword at
/// M0 = 8 (one atomic add of 20 each, the old value to every lane), then all 32 `ds_consume` it;
/// `ds_write_addtid_b32` with M0 = 64 and offset 4 puts each lane's id at 68 + 4 × lane, read
/// back by address and by `ds_read_addtid_b32`. Stored to `s[0:1]` + 0, 512, 768, 256 and 384.
const LDS_BY_M0: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0x7E04_0280, // v_mov_b32_e32 v2, 0
    0x7E06_02C1, // v_mov_b32_e32 v3, -1
    0x7E0C_02C1, // v_mov_b32_e32 v6, -1
    0xD834_0008, 0x0000_0202, // ds_write_b32 v2, v2 offset:8
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7D88_0094, // v_cmp_gt_u32_e32 vcc_lo, 20, v0
    0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
    0xBEFC_0388, // s_mov_b32 m0, 8
    0xD8F8_0000, 0x0300_0000, // ds_append v3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD8F8_0000, 0x0600_0000, // ds_append v6
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x887E_047E, // s_or_b32 exec_lo, exec_lo, s4
    0xDC70_8000, 0x0000_0301, // global_store_dword v1, v3, s[0:1]
    0xDC70_8200, 0x0000_0601, // global_store_dword v1, v6, s[0:1] offset:512
    0xD8F4_0000, 0x0900_0000, // ds_consume v9
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xDC70_8300, 0x0000_0901, // global_store_dword v1, v9, s[0:1] offset:768
    0xBEFC_03C0, // s_mov_b32 m0, 64
    0xDAC0_0004, 0x0000_0000, // ds_write_addtid_b32 v0 offset:4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD8D8_0044, 0x0700_0001, // ds_read_b32 v7, v1 offset:68
    0xDAC4_0004, 0x0500_0000, // ds_read_addtid_b32 v5 offset:4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xDC70_8100, 0x0000_0701, // global_store_dword v1, v7, s[0:1] offset:256
    0xDC70_8180, 0x0000_0501, // global_store_dword v1, v5, s[0:1] offset:384
    0xBF81_0000, // s_endpgm
];

/// `ds_write_addtid_b32` and `ds_read_addtid_b32` in a wave64 group of 64 (two host waves on
/// Metal): each lane's dword is at 68 + 4 × its console lane, read back by address too. Stored to
/// `s[0:1]` + 1024 and 1280.
const ADDTID_WAVE64: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xBEFC_03C0, // s_mov_b32 m0, 64
    0xDAC0_0004, 0x0000_0000, // ds_write_addtid_b32 v0 offset:4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD8D8_0044, 0x0700_0001, // ds_read_b32 v7, v1 offset:68
    0xDAC4_0004, 0x0500_0000, // ds_read_addtid_b32 v5 offset:4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xDC70_8400, 0x0000_0701, // global_store_dword v1, v7, s[0:1] offset:1024
    0xDC70_8500, 0x0000_0501, // global_store_dword v1, v5, s[0:1] offset:1280
    0xBF81_0000, // s_endpgm
];

/// `words` as one compute group of `threads` with 512 bytes of LDS and `s[0:1]` a root constant
/// pair, translated with the host's options, run once with `s[0:1]` = `VA_A`.
fn run_with_lds(t: &mut Title<Metal>, words: &[u32], wave64: bool, threads: u32) {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty).expect("container");
    let cs = emit_with(&c, &native, &p, &st, &io, &res, shaders::options()).expect("emit");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "lds") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(VA_A));
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
}

#[test]
fn lds_append_consume_and_addtid_follow_m0_on_the_gpu() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    run_with_lds(&mut t, LDS_BY_M0, false, 32);
    let first: Vec<u32> = (0..32).map(|i| if i < 20 { 0 } else { u32::MAX }).collect();
    assert_eq!(f.get(0x2_0000, 32), first, "the first ds_append");
    let second: Vec<u32> = (0..32).map(|i| if i < 20 { 20 } else { u32::MAX }).collect();
    assert_eq!(f.get(0x2_0000 + 512, 32), second, "the second ds_append");
    assert_eq!(f.get(0x2_0000 + 768, 32), vec![40; 32], "ds_consume");
    let ids: Vec<u32> = (0..32).collect();
    assert_eq!(f.get(0x2_0000 + 256, 32), ids, "ds_write_addtid_b32");
    assert_eq!(f.get(0x2_0000 + 384, 32), ids, "ds_read_addtid_b32");
    run_with_lds(&mut t, ADDTID_WAVE64, true, 64);
    let ids: Vec<u32> = (0..64).collect();
    assert_eq!(f.get(0x2_0000 + 1024, 64), ids, "wave64 ds_write_addtid_b32");
    assert_eq!(f.get(0x2_0000 + 1280, 64), ids, "wave64 ds_read_addtid_b32");
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A structured buffer view (16-byte elements) whose descriptor the program loads and then clears
/// the stride of (`s_and_b32` of dword 1 with 0xc000ffff, a title's form): every lane loads by
/// index and offset, so with stride 0 it reads dword `lane` (index × 0 + lane × 4, RDNA2 ISA
/// 8.1.5), and stores it to a raw view.
const STRIDE_CLEARED: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xF408_0302, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8709_FF09, 0xC000_FFFF, // s_and_b32 s9, s9, 0xc000ffff
    0xE030_3000, 0x8002_0200, // buffer_load_dword v2, v[0:1], s[8:11], 0 idxen offen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_1000, 0x8003_0201, // buffer_store_dword v2, v1, s[12:15], 0 offen
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_descriptor_with_its_stride_cleared_reads_the_view_raw_on_the_gpu() {
    use baremetal_shader::native::{ResourceType, UsedResource};
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let src: Vec<u32> = (0..64).map(|i| i * 7 + 3).collect();
    f.put(0x2_1000, &src);
    f.put(0x2_2000, &[0u32; 64]);
    // The title's heap: a structured SRV of 16-byte elements, then a raw UAV.
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let (rs, rd) = (0x57D_0001usize, 0x57D_0002usize);
    t.host.register_buffer(rs, VA_A + 0x1000, 4096);
    t.host.register_buffer(rd, VA_A + 0x2000, 4096);
    let mut srv = [0u32; 10];
    (srv[1], srv[6], srv[7]) = (1, 16, 16);
    let mut uav = [0u32; 10];
    (uav[1], uav[4], uav[8]) = (1, 64, 1);
    crate::descriptor::create_srv(std::ptr::null(), rs as _, &srv, start);
    crate::descriptor::create_uav(std::ptr::null(), rd as _, std::ptr::null(), &uav, start + 32);
    assert!(t.host.mirror(start).unwrap() && t.host.mirror(start + 32).unwrap());
    let used = |kind, table_offset_dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords: 4,
        user_data: 4,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: vec![used(ResourceType::Srv, 0, 16), used(ResourceType::Uav, 8, 0)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
        code: STRIDE_CLEARED.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty).expect("container");
    let cs = emit_with(&c, &native, &p, &st, &io, &res, shaders::options()).expect("emit");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "stride") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_2000, 32), src[..32]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn clamped_integer_carry_mad_sad_and_half_packs_saturate_on_the_gpu() {
    const CLAMPED: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0x7E08_02FF,
        0x7FFF_FFF0, // v_mov_b32_e32 v4, 0x7ffffff0
        0xD77F_8002,
        0x0202_0104, // v_add_nc_i32 v2, v4, v0 clamp
        0xDC70_8000,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] (offset 0)
        0x7E08_02FF,
        0x8000_0010, // v_mov_b32_e32 v4, 0x80000010
        0xD776_8002,
        0x0202_0104, // v_sub_nc_i32 v2, v4, v0 clamp
        0xDC70_8080,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:128
        0x7E08_02D0, // v_mov_b32_e32 v4, -16
        0xD70F_8A02,
        0x0202_0104, // v_add_co_u32 v2, s10, v4, v0 clamp
        0xDC70_8100,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:256
        0xD501_0003,
        0x0029_288A, // v_cndmask_b32_e64 v3, 10, 20, s10
        0xDC70_8180,
        0x0000_0301, // global_store_dword v1, v3, s[0:1] offset:384
        0xD710_8A02,
        0x0201_2900, // v_sub_co_u32 v2, s10, v0, 20 clamp
        0xDC70_8200,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:512
        0xD501_0003,
        0x0029_288A, // v_cndmask_b32_e64 v3, 10, 20, s10
        0xDC70_8280,
        0x0000_0301, // global_store_dword v1, v3, s[0:1] offset:640
        0x7E08_02FF,
        0x0080_0000, // v_mov_b32_e32 v4, 0x800000
        0x7E0C_02FF,
        0xF800_0000, // v_mov_b32_e32 v6, 0xf8000000
        0xD543_8002,
        0x041A_0104, // v_mad_u32_u24 v2, v4, v0, v6 clamp
        0xDC70_8300,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:768
        0x7E08_02FF,
        0xFF80_0000, // v_mov_b32_e32 v4, 0xff800000
        0x7E0C_02FF,
        0x8800_0000, // v_mov_b32_e32 v6, 0x88000000
        0xD542_8002,
        0x041A_0104, // v_mad_i32_i24 v2, v4, v0, v6 clamp
        0xDC70_8380,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:896
        0x3408_008C, // v_lshlrev_b32_e32 v4, 12, v0
        0xD76A_0002,
        0x0202_0104, // v_cvt_pk_u16_u32 v2, v4, v0
        0xDC70_8400,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1024
        0x7E0A_02FF,
        0xFFFF_F830, // v_mov_b32_e32 v5, -2000
        0xD569_0005,
        0x0202_0105, // v_mul_lo_u32 v5, v5, v0
        0xD76B_0002,
        0x0202_0B04, // v_cvt_pk_i16_i32 v2, v4, v5
        0xDC70_8480,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1152
        0x4A08_00CC, // v_add_nc_u32_e32 v4, -12, v0
        0x7E08_0B04, // v_cvt_f32_i32_e32 v4, v4
        0x1008_08FF,
        0x3E00_0000, // v_mul_f32_e32 v4, 0.125, v4
        0x0A0A_08F2, // v_subrev_f32_e32 v5, 1.0, v4
        0xD52F_8002,
        0x0202_0B04, // v_cvt_pkrtz_f16_f32_e64 v2, v4, v5 clamp
        0xDC70_8500,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1280
        0x7E04_02FF,
        0xABCD_0000, // v_mov_b32_e32 v2, 0xabcd0000
        0xD58A_8002,
        0x0201_0104, // v_cvt_f16_f32_e64 v2, v4 clamp
        0xDC70_8580,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1408
        0x7E08_02FF,
        0x7FF0_FFF0, // v_mov_b32_e32 v4, 0x7ff0fff0
        0x340A_0090, // v_lshlrev_b32_e32 v5, 16, v0
        0x380A_0B00, // v_or_b32_e32 v5, v0, v5
        0xCC0A_C002,
        0x1A02_0B04, // v_pk_add_u16 v2, v4, v5 clamp
        0xDC70_8600,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1536
        0x7E08_02FF,
        0x8010_7FF0, // v_mov_b32_e32 v4, 0x80107ff0
        0xCC03_C002,
        0x1A02_0B04, // v_pk_sub_i16 v2, v4, v5 clamp
        0xDC70_8680,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1664
        0x7E08_0290, // v_mov_b32_e32 v4, 16
        0x7E0A_0280, // v_mov_b32_e32 v5, 0
        0x4A0C_00FF,
        0xFFFF_FFE8, // v_add_nc_u32_e32 v6, 0xffffffe8, v0
        0xD55A_8002,
        0x041A_0B04, // v_sad_u8 v2, v4, v5, v6 clamp
        0xDC70_8700,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1792
        0x7E08_02FF,
        0x8000_0000, // v_mov_b32_e32 v4, 0x80000000 (-32768 in high half)
        0x7E0C_02FF,
        0x7FFF_0010, // v_mov_b32_e32 v6, 0x7fff0010
        0xD775_9802,
        0x041A_0904, // v_mad_i32_i16 v2, v4, v4, v6 op_sel:[1,1,0,0] clamp
        0xDC70_8780,
        0x0000_0201, // global_store_dword v1, v2, s[0:1] offset:1920
        0xBF81_0000, // s_endpgm
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    run_with_lds(&mut t, CLAMPED, false, 32);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);

    let slot = |k: usize| f.get(0x2_0000 + k * 128, 32);
    assert_eq!(
        slot(0),
        (0..32i32).map(|i| 0x7FFF_FFF0i32.saturating_add(i) as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        slot(1),
        (0..32i32).map(|i| (i32::MIN + 16).saturating_sub(i) as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        slot(2),
        (0..32u32).map(|i| 0xFFFF_FFF0u32.saturating_add(i)).collect::<Vec<_>>()
    );
    assert_eq!(
        slot(3),
        (0..32u32).map(|i| if i >= 16 { 20 } else { 10 }).collect::<Vec<_>>(),
        "v_add_co_u32 clamp must preserve un-clamped carry mask"
    );
    assert_eq!(slot(4), (0..32u32).map(|i| i.saturating_sub(20)).collect::<Vec<_>>());
    assert_eq!(
        slot(5),
        (0..32u32).map(|i| if i < 20 { 20 } else { 10 }).collect::<Vec<_>>(),
        "v_sub_co_u32 clamp must preserve un-clamped borrow mask"
    );
    assert_eq!(
        slot(6),
        (0..32u64)
            .map(|i| (i * 0x80_0000 + 0xF800_0000).min(u64::from(u32::MAX)) as u32)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(7),
        (0..32i64)
            .map(|i| (-i * 0x80_0000 + (-0x7800_0000i64)).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(8),
        (0..32u32).map(|i| ((i * 4096).min(0xFFFF)) | (i << 16)).collect::<Vec<_>>()
    );
    assert_eq!(
        slot(9),
        (0..32i32)
            .map(|i| {
                let lo = (i * 4096).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u32 & 0xFFFF;
                let hi = (-2000 * i).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u32 & 0xFFFF;
                lo | (hi << 16)
            })
            .collect::<Vec<_>>()
    );
    // Exact powers/multiples of 0.125 clamped to [0.0, 1.0] in f16:
    let f16_exact = |x: f32| -> u32 {
        let x = x.clamp(0.0, 1.0);
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        ((exp as u32) << 10) | mant
    };
    assert_eq!(
        slot(10),
        (0..32i32)
            .map(|i| {
                let v4 = (i - 12) as f32 * 0.125;
                let v5 = v4 - 1.0;
                f16_exact(v4) | (f16_exact(v5) << 16)
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(11),
        (0..32i32)
            .map(|i| 0xABCD_0000 | f16_exact((i - 12) as f32 * 0.125))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(12),
        (0..32u32)
            .map(|i| (0xFFF0u32 + i).min(0xFFFF) | (((0x7FF0u32 + i).min(0xFFFF)) << 16))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(13),
        (0..32i32)
            .map(|i| {
                let lo = (0x7FF0 - i).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u32 & 0xFFFF;
                let hi = (i32::from(i16::MIN) + 16 - i).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u32 & 0xFFFF;
                lo | (hi << 16)
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        slot(14),
        (0..32u32)
            .map(|i| 0xFFFF_FFE8u32.wrapping_add(i).saturating_add(16))
            .collect::<Vec<_>>()
    );
    // (-32768) * (-32768) = +2^30 (0x4000_0000); + 0x7fff0010 overflows i32 -> saturates at 0x7fffffff.
    assert_eq!(slot(15), vec![i32::MAX as u32; 32]);
}

/// A compute program's buffer descriptor built around an address it computes from its root
/// constants (`docs/native-host.md`, "Computed compute buffers"), run on the GPU: each lane builds
/// a raw descriptor over `s[0:1] + 16` (bounds mode 3, a byte count in dword 2) and loads dword
/// `lane` from it by byte offset, then stores it to `dst[lane]` (`s[2:3]`). The host reads title
/// memory there (`zero_copy_memory`), above 4 GiB too; past the byte count a lane reads 0.
#[test]
fn a_compute_buffer_descriptor_around_a_computed_address_loads_title_memory() {
    let program = |bytes: u32| -> Vec<u32> {
        vec![
            0x8004_9000, // s_add_u32 s4, s0, 16
            0x8205_8001, // s_addc_u32 s5, s1, 0
            0x8705_FF05,
            0x0000_FFFF, // s_and_b32 s5, s5, 0xffff (stride 0)
            0xBE86_03FF,
            bytes, // s_mov_b32 s6, <bytes>
            0xBE87_03FF,
            0x3101_4FAC, // s_mov_b32 s7, 0x31014fac (raw dwords, bounds mode 3: the byte count)
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE030_1000,
            0x8001_0201, // buffer_load_dword v2, v1, s[4:7], 0 offen
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xDC70_8000,
            0x0002_0201, // global_store_dword v1, v2, s[2:3]
            0xBF81_0000, // s_endpgm
        ]
    };
    // As the host translates it: an FSPX container whose root constants (root type 0, user
    // data 0) reach the four user SGPRs.
    let mut constants = [0u8; 32];
    constants[0] = 0x41;
    constants[4..6].copy_from_slice(&[2, 0]);
    constants[16] = 1;
    constants[20..23].copy_from_slice(&[4, 0, 0]);
    constants[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    // Source dwords at VA_A + 0x1000 + 16 (pool offset 0x2_1010).
    let src: Vec<u32> = (0..32u32).map(|i| 0x5000_0000 | i * 7 + 3).collect();
    f.put(0x2_1010, &src);
    let [a, b] = halves(VA_A + 0x1000);
    let [c, d] = halves(VA_A + 0x4_0000);
    for bytes in [128u32, 64] {
        let c0 = crate::pipeline::test_compute_container(&program(bytes), &[constants], 4);
        let cs = shaders::translate(&c0).expect("translates");
        assert!(cs.memory, "reads title memory through the page table");
        dispatch(&mut t, &cs, &[a, b, c, d], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let want: Vec<u32> = (0..32).map(|i| if 4 * i < bytes { src[i as usize] } else { 0 }).collect();
        assert_eq!(f.get(0x6_0000, 32), want, "{bytes} bytes");
    }
}

/// A compute shader's computed buffer descriptor in structured bounds mode 0 (`0x01014fac`):
/// - With `stride = 0`, every lane's byte offset is checked against `0`, so every lane reads `0`
///   even when `num_records` is non-zero.
/// - With `stride = 8` and `num_records = 20`, `idxen` at `offset:4` reads dword 1 of each 8-byte
///   record in lanes `0..20` and `0` in lanes `20..32`.
/// - With `stride = 4` and `offset:4`, `offset >= stride` under mode 0 so every lane reads `0`.
#[test]
fn a_compute_buffer_descriptor_honours_stride_and_mode_zero_bounds_on_the_gpu() {
    let program = |stride: u32, records: u32, indexed: bool| -> Vec<u32> {
        let (load0, load1) = if indexed {
            // buffer_load_dword v2, v0, s[4:7], 0 idxen offset:4
            (0xE030_2004u32, 0x8001_0200u32)
        } else {
            // buffer_load_dword v2, v1, s[4:7], 0 offen
            (0xE030_1000, 0x8001_0201)
        };
        vec![
            0x8004_9000, // s_add_u32 s4, s0, 16
            0x8205_8001, // s_addc_u32 s5, s1, 0
            0x8705_FF05,
            0x0000_FFFF, // s_and_b32 s5, s5, 0xffff
            0x8805_FF05,
            stride << 16, // s_or_b32 s5, s5, (stride << 16)
            0xBE86_03FF,
            records, // s_mov_b32 s6, <records>
            0xBE87_03FF,
            0x0101_4FAC, // s_mov_b32 s7, 0x01014fac (bounds mode 0: structured)
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            load0,
            load1,
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xDC70_8000,
            0x0002_0201, // global_store_dword v1, v2, s[2:3]
            0xBF81_0000, // s_endpgm
        ]
    };
    let mut constants = [0u8; 32];
    constants[0] = 0x41;
    constants[4..6].copy_from_slice(&[2, 0]);
    constants[16] = 1;
    constants[20..23].copy_from_slice(&[4, 0, 0]);
    constants[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let src: Vec<u32> = (0..64u32).map(|i| 0x6000_0000 | i * 11 + 5).collect();
    f.put(0x2_1010, &src);
    let [a, b] = halves(VA_A + 0x1000);
    let [c, d] = halves(VA_A + 0x4_0000);

    for (label, stride, records, indexed, want) in [
        ("mode 0 stride 0", 0u32, 128u32, false, vec![0u32; 32]),
        (
            "mode 0 stride 8 offset 4",
            8,
            20,
            true,
            (0..32)
                .map(|i| if i < 20 { src[2 * i + 1] } else { 0 })
                .collect::<Vec<_>>(),
        ),
        ("mode 0 stride 4 offset 4", 4, 20, true, vec![0u32; 32]),
    ] {
        f.put(0x6_0000, &[CANARY; 32]);
        let c0 = crate::pipeline::test_compute_container(&program(stride, records, indexed), &[constants], 4);
        let cs = shaders::translate(&c0).expect(label);
        dispatch(&mut t, &cs, &[a, b, c, d], false);
        assert_eq!(t.shaders.refusals(), 0, "{label}: {:?}", t.shaders.refused);
        assert_eq!(f.get(0x6_0000, 32), want, "{label}");
    }
}

#[test]
fn saturating_conversions_store_constant_and_loaded_values() {
    if baremetal_core::switches::SHADER_OPT.var().ok().as_deref() != Some("32768") {
        return;
    }
    let Some(mut title) = title() else { return };
    let fixture = Fixture::new(&title);
    let src = 0x2_0000;
    let dst = 0x6_0000;
    let [s0, s1] = halves(VA_A);
    let [s2, s3] = halves(VA_A + 0x4_0000);
    let inputs: [u32; 16] = [
        0x7fc0_0001, 0xff80_0001, 0x7f80_0000, 0xff80_0000,
        0xcf00_0001, 0xcf00_0000, 0x4eff_ffff, 0x4f00_0000,
        0x4f7f_ffff, 0x4f80_0000, 0xbf00_0000, 0x3eff_ffff,
        0x3f00_0000, 0x8000_0001, 0, 0x8000_0000,
    ];
    let expected = |bits: u32, op: u32| {
        let x = f32::from_bits(bits);
        let value = if x.is_subnormal() { 0.0 } else { f64::from(x) };
        match op {
            7 => x as u32,
            8 => (x as i32) as u32,
            _ if value.is_nan() => (if bits >> 31 != 0 { i32::MIN } else { i32::MAX }) as u32,
            12 => (value + 0.5).floor() as i32 as u32,
            _ => value.floor() as i32 as u32,
        }
    };
    fixture.put(src, &inputs);
    for op in [7, 8, 12, 13] {
        for literal in std::iter::once(None).chain(inputs.map(Some)) {
            let mut words = vec![0x3402_0082]; // v_lshlrev_b32 v1, 2, v0
            match literal {
                Some(bits) => words.extend([0x7E04_02FF, bits]), // v_mov_b32 v2, literal
                None => words.extend([0xDC30_8000, 0x0200_0001, 0xBF8C_3F70]), // load + wait
            }
            words.extend([
                0x7E06_0102 | (op << 9), // v_cvt_* v3, v2
                0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
                0xBF81_0000,
            ]);
            let lanes = if literal.is_some() { 1 } else { 16 };
            let host = translate_io(&words, 4, 0, lanes, shaders::options());
            fixture.put(dst, &[CANARY; 16]);
            dispatch(&mut title, &host, &[s0, s1, s2, s3], false);
            let want: Vec<_> = literal.map_or_else(|| inputs.to_vec(), |bits| vec![bits])
                .into_iter().map(|bits| expected(bits, op)).collect();
            assert_eq!(fixture.get(dst, want.len()), want, "opcode {op}, literal {literal:?}");
        }
    }
}
