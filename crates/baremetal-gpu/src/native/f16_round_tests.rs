//! 16-bit float results on Metal, against the console's rounding for every f32 there is, and what
//! a chain of `v_fma_f16` costs. Synthetic programs of our own; skipped without the Metal Shader
//! Converter.
//!
//! `f32_to_f16_every_input_rounds_as_the_console`: each lane converts 8,192 f32s with
//! `v_cvt_f16_f32` (the same rounding as every 16-bit float result, `Lower::narrow16`) and folds
//! them into a hash; two dispatches of 4,096 groups of 64 cover all 2^32 inputs, and the CPU folds
//! the console's results ([`console_f16`]) the same way. `f16_fma_chain_cost` (ignored, a
//! benchmark): one group of 64 threads, 16 dependent chains of `v_fma_f16`, against 12 of
//! `v_fma_f32`.

use super::addr_tests::title;
use crate::native::list::NativeList;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::native::shaders;
use crate::native::title::{Pipe, Title};
use baremetal_metal::mem::Alias;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;

const VA: u64 = 0x23_4560_0000;
const LEN: usize = 4 << 20;
const S_ENDPGM: u32 = 0xBF81_0000;

/// The half the console makes of f32 `x` in its default mode: to nearest even, denormal halves
/// kept, an f32 denormal a zero of its sign, a NaN the top of its payload, quieted.
fn console_f16(x: u32) -> u32 {
    let sign = x >> 16 & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let h = if a > 0x7F80_0000 {
        0x7E00 | (a >> 13 & 0x3FF)
    } else if a >= 0x4780_0000 {
        0x7C00
    } else if a >= 0x3880_0000 {
        // Normal: 10 mantissa bits, the 13 below rounded.
        let (m, e) = (a & 0x7F_FFFF, (a >> 23) - 112);
        let (q, r) = (m >> 13, m & 0x1FFF);
        let up = r > 0x1000 || (r == 0x1000 && q & 1 == 1);
        ((e << 10) | q) + up as u32
    } else if a >> 23 == 0 {
        0
    } else {
        // Denormal half: units of 2^-24.
        let (m, e) = (a & 0x7F_FFFF | 0x80_0000, a >> 23);
        let s = 126 - e; // the value is m * 2^(e - 150), (m >> s) units of 2^-24
        if s > 31 {
            0
        } else {
            let (q, r, half) = (m >> s, m & ((1 << s) - 1), 1u32 << (s - 1));
            q + (r > half || (r == half && q & 1 == 1)) as u32
        }
    };
    h | sign
}

/// A pool of [`LEN`] bytes shown to the title at [`VA`].
struct Pool {
    mem: Alias,
}

impl Pool {
    fn new(t: &Title<Metal>) -> Pool {
        let mem = Alias::new(LEN).unwrap();
        let info = PoolInfo {
            id: 9,
            base: mem.primary as usize,
            len: LEN,
            memory_entry: None,
        };
        let m = t.host.memory();
        m.pool_created(&info);
        m.mapped(VA as usize, LEN, &info, 0);
        Pool { mem }
    }

    fn get(&self, n: usize) -> Vec<u32> {
        // SAFETY: inside the pool; read after the fence wait.
        unsafe { std::slice::from_raw_parts(self.mem.primary.cast::<u32>(), n).to_vec() }
    }
}

fn translate(words: &[u32], rsrc2: u32) -> HostShader {
    super::addr_tests::translate_io(words, 5, rsrc2, 64, shaders::options())
}

/// Runs `shader` over `groups` groups with root constants `root`, `runs` times; the fastest run's
/// wall time in ms.
fn run(t: &mut Title<Metal>, shader: &HostShader, root: &[u32], groups: u32, runs: usize) -> f64 {
    let Pipe::Compute(pso) = t.compute_pipe(shader, "f16 round") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, root);
    l.dispatch(groups, 1, 1).unwrap();
    let mut best = f64::MAX;
    for _ in 0..runs {
        let at = std::time::Instant::now();
        super::run(&t.host, &[&l]);
        best = best.min(at.elapsed().as_secs_f64() * 1e3);
    }
    best
}

const PER_LANE: u32 = 8192;
const GROUPS: u32 = 4096;

/// `s0` the stride between a lane's inputs, `s[2:3]` the hashes, `s4` the first input; `s5` the
/// group id. Lane `gid` converts `s4 + gid + i * s0` for `i` below [`PER_LANE`].
fn convert_program() -> Vec<u32> {
    vec![
        0xD746_0001, // v_lshl_add_u32 v1, s5, 6, v0
        5 | 0x86 << 9 | 0x100 << 18,
        0x3404_0282, // v_lshlrev_b32 v2, 2, v1
        0x4A06_0204, // v_add_nc_u32 v3, s4, v1
        0x7E08_0280, // v_mov_b32 v4, 0
        0xBE8A_03FF, // s_mov_b32 s10, PER_LANE
        PER_LANE,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0A_1503, // v_cvt_f16_f32 v5, v3
        0x3A08_0B04, // v_xor_b32 v4, v4, v5
        0xD569_0004, // v_mul_lo_u32 v4, v4, 0x01000193
        0x104 | 0xFF << 9,
        0x0100_0193,
        0x4A06_0600, // v_add_nc_u32 v3, s0, v3
        0x808A_810A, // s_sub_u32 s10, s10, 1
        0xBF07_800A, // s_cmp_lg_u32 s10, 0
        0xBF85_FFF6, // s_cbranch_scc1 (back to v_mov_b32 v5, 0)
        0xDC70_8000, // global_store_dword v2, v4, s[2:3]
        0x0002_0402,
        S_ENDPGM,
    ]
}

#[test]
fn f32_to_f16_every_input_rounds_as_the_console() {
    let Some(mut t) = title() else { return };
    let pool = Pool::new(&t);
    let cs = translate(&convert_program(), 1 << 7);
    let lanes = GROUPS * 64;
    for half in 0..2u32 {
        let base = half << 31;
        let root = [lanes, 0, VA as u32, (VA >> 32) as u32, base];
        run(&mut t, &cs, &root, GROUPS, 1);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = pool.get(lanes as usize);
        let want: Vec<u32> = std::thread::scope(|s| {
            let parts: Vec<_> = (0..16u32)
                .map(|p| {
                    s.spawn(move || {
                        let n = lanes / 16;
                        (p * n..(p + 1) * n)
                            .map(|gid| {
                                let mut h = 0u32;
                                for i in 0..PER_LANE {
                                    let x = base.wrapping_add(gid).wrapping_add(i * lanes);
                                    h = (h ^ console_f16(x)).wrapping_mul(0x0100_0193);
                                }
                                h
                            })
                            .collect::<Vec<u32>>()
                    })
                })
                .collect();
            parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
        });
        let wrong: Vec<u32> = (0..lanes)
            .filter(|&g| got[g as usize] != want[g as usize])
            .take(8)
            .collect();
        assert!(
            wrong.is_empty(),
            "inputs from {base:#x}: lanes {wrong:?} differ (lane gid converts gid + i * {lanes})"
        );
    }
}

/// The reference's edge cases: ties both ways, the largest half and the overflow, denormal halves
/// and their ties, f32 denormals, zeros, infinities and NaNs.
#[test]
fn the_cpu_reference_rounds_as_the_console() {
    for (x, want) in [
        (0x3f80_1000, 0x3c00),
        (0x3f80_3000, 0x3c02),
        (0x3f80_0fff, 0x3c00),
        (0x3f80_1001, 0x3c01),
        (0x477f_f000, 0x7c00),
        (0x477f_efff, 0x7bff),
        (0x3380_0000, 0x0001),
        (0x3300_0000, 0x0000),
        (0x33c0_0000, 0x0002),
        (0x3340_0000, 0x0001),
        (0xb800_0000, 0x8200),
        (0x387f_c000, 0x03ff),
        (0x387f_f000, 0x0400),
        (0x0000_0001, 0x0000),
        (0x8000_0000, 0x8000),
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
        (0x7fc0_0001, 0x7e00),
        (0xffff_ffff, 0xffff),
    ] {
        assert_eq!(console_f16(x), want, "{x:#x}");
    }
}

/// The multiply-add chains of [`chain_program`]: 16 in `v2`..`v9`'s halves, or 12 in `v2`..`v13`.
fn chains(f16: bool) -> u32 {
    if f16 { 16 } else { 12 }
}

/// [`chains`] chains of `iters` multiply-adds each, `v_fma_f16` or `v_fma_f32`, of `v14` and
/// `v15` (each lane's id); 8 rows of results (the f32 chains summed into `v2`..`v9`).
fn chain_program(f16: bool, iters: u32) -> Vec<u32> {
    let mut w = vec![
        0x7E1C_0280, // v_mov_b32 v14, 0
        0x7E1E_0280, // v_mov_b32 v15, 0
    ];
    if f16 {
        w.push(0x7E1C_A100); // v_cvt_f16_u16 v14, v0
        w.push(0x7E1E_A100); // v_cvt_f16_u16 v15, v0
    } else {
        w.push(0x7E1C_0D00); // v_cvt_f32_u32 v14, v0
        w.push(0x7E1E_0D00); // v_cvt_f32_u32 v15, v0
    }
    for r in 2..14 {
        w.push(0x7E00_0280 | r << 17); // v_mov_b32 vr, 0
    }
    w.extend([0xBE8A_03FF, iters]); // s_mov_b32 s10, iters
    let body = w.len();
    for k in 0..chains(f16) {
        let src = 0x10E | 0x10F << 9;
        if f16 {
            // v_fma_f16 vr(.hi), v14, v15, vr(.hi)
            let r = 2 + k / 2;
            let hi = if k % 2 == 1 { 0x6000 } else { 0 };
            w.extend([0xD74B_0000 | hi | r, src | (0x100 + r) << 18]);
        } else {
            // v_fma_f32 vr, v14, v15, vr
            let r = 2 + k;
            w.extend([0xD54B_0000 | r, src | (0x100 + r) << 18]);
        }
    }
    w.push(0x808A_810A); // s_sub_u32 s10, s10, 1
    w.push(0xBF07_800A); // s_cmp_lg_u32 s10, 0
    let back = (body as i32 - (w.len() as i32 + 1)) as u32 & 0xFFFF;
    w.push(0xBF85_0000 | back); // s_cbranch_scc1 body
    if !f16 {
        for r in 2..6 {
            // v_add_f32 vr, vr, v(r+8)
            w.push(0x0600_0000 | r << 17 | (r + 8) << 9 | (0x100 + r));
        }
    }
    w.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    for r in 0..8 {
        // global_store_dword v1, v(2+r), s[2:3] offset:256 r
        w.extend([0xDC70_8000 | 256 * r, 0x0002_0001 | (2 + r) << 8]);
    }
    w.push(S_ENDPGM);
    w
}

/// `BAREMETAL_REQUIRE_GPU=1 cargo test -p baremetal-gpu f16_fma_chain_cost -- --ignored --nocapture`
#[test]
#[ignore = "manual Metal timing of dependent f16 and f32 multiply-add chains (#607)"]
fn f16_fma_chain_cost() {
    let Some(mut t) = title() else { return };
    let pool = Pool::new(&t);
    let iters = 16000;
    let root = [0, 0, VA as u32, (VA >> 32) as u32, 0];
    // Warm up, then alternate and keep the fastest of each: the GPU's clock varies between runs.
    let warm = translate(&chain_program(true, iters), 0);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while std::time::Instant::now() < until {
        run(&mut t, &warm, &root, 64, 1);
    }
    for f16 in [true, false, true, false, true, false] {
        let cs = translate(&chain_program(f16, iters), 0);
        let ms = run(&mut t, &cs, &root, 1, 40);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let out = pool.get(8 * 64);
        let hash = out
            .iter()
            .fold(0u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100_0000_01B3));
        eprintln!(
            "{}: dxil {} bytes, one group of 64, {} multiply-adds a lane: {ms:.3} ms \
             ({:.2} ns each), results hash {hash:#018x}",
            if f16 { "v_fma_f16" } else { "v_fma_f32" },
            cs.dxil.len(),
            iters * chains(f16),
            ms * 1e6 / (iters * chains(f16)) as f64,
        );
    }
}
