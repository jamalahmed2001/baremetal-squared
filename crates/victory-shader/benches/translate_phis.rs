//! Translate fixed synthetic ACCC containers many times; report ns/translate and
//! the fill_phis / live_edges split. No title files: containers are built here.

use std::hint::black_box;
use std::time::Instant;

use victory_shader::dxbc::{self, FourCC};
use victory_shader::emit::{self, HostShader, take_lower_timing};

const S_ENDPGM: u32 = 0xBF81_0000;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Minimal FSPX/ACCC compute part (same layout as `native::tests::fspx`).
fn fspx_accc(code: &[u8], rsrc2: u32, threads: [u16; 3], wave32: bool) -> Vec<u8> {
    const FSPX_HEADER: usize = 0x10;
    const FSPX_PACKET: u32 = 0;
    const FSPX_CODE: u32 = 6;
    const FSPX_METADATA: u32 = 7;
    const PACKET_WAVE32: u16 = 1 << 4;
    let le = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let flags = if wave32 { PACKET_WAVE32 } else { 0 };
    let packet = le(&[
        0,
        0,
        0,
        u32::from(threads[0]) | u32::from(threads[1]) << 16,
        u32::from(threads[2]) | u32::from(flags) << 16,
        if wave32 { 1 } else { 3 },
        rsrc2,
    ]);
    let mut hash = [0u8; 32];
    hash[0] = 0x43;
    // UAV table at user-data dword 4, root slot 1 (as valu_tests::fspx_cs).
    let resource = {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4] = 3; // UAV
        r[5] = 3; // table
        r[16] = 1;
        r[20..23].copy_from_slice(&[4, 4, 1]); // 4 dwords, user_data 4, slot 1
        r[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        r
    };
    let mut meta = le(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
    meta.extend_from_slice(&[0x40, 4, 1, 0]);
    meta.extend_from_slice(&resource);
    meta.extend_from_slice(&hash);
    let len = meta.len() as u32 - 0x14;
    meta[4..8].copy_from_slice(&len.to_le_bytes());
    let blobs: [(u32, &[u8]); 4] = [
        (FSPX_PACKET, &packet),
        (1, &[0; 0x14]),
        (FSPX_CODE, code),
        (FSPX_METADATA, &meta),
    ];
    let mut out = vec![0u8; FSPX_HEADER + 16 * blobs.len()];
    for (i, (kind, blob)) in blobs.iter().enumerate() {
        let at = out.len().next_multiple_of(16);
        out.resize(at, 0);
        let entry = le(&[*kind, at as u32, blob.len() as u32, 0]);
        out[FSPX_HEADER + 16 * i..FSPX_HEADER + 16 * (i + 1)].copy_from_slice(&entry);
        out.extend_from_slice(blob);
    }
    let header = le(&[
        u32::from_le_bytes(*b"FSPX"),
        1,
        blobs.len() as u32,
        out.len() as u32,
    ]);
    out[..16].copy_from_slice(&header);
    dxbc::build(&[(FourCC::ACCC, &out)])
}

fn straight() -> Vec<u8> {
    let words = [
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x4A00_0081, // v_add_nc_u32 v0, 1, v0
        0xE070_0000,
        0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        S_ENDPGM,
    ];
    fspx_accc(&words_to_bytes(&words), 5 << 1, [64, 1, 1], true)
}

fn diamond() -> Vec<u8> {
    // Per-lane diamond on v0 (thread id): two arms join into a store.
    let words = [
        0xBE85_0380u32,
        0xF408_0202,
        0xFA00_0000,
        0x7D880080, // v_cmp_eq_u32 vcc_lo, 0, v0
        0xBEFE_036A, // s_mov_b32 exec_lo, vcc_lo
        0xBF88_0002, // s_cbranch_execz +2
        0x4A00_0081, // v_add_nc_u32 v0, 1, v0
        0xBF82_0001, // s_branch join
        0x4A00_0082, // v_add_nc_u32 v0, 2, v0
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xE070_0000,
        0x8002_0000,
        S_ENDPGM,
    ];
    fspx_accc(&words_to_bytes(&words), 5 << 1, [64, 1, 1], true)
}

/// Join fan-in: D joins, each reached by K bit-tests of the group id (fills many phis).
fn many_joins(k: u32, d: u32) -> Vec<u8> {
    let mut words = vec![
        0xBE85_0380u32,
        0xF408_0202,
        0xFA00_0000,
        0xBE86_0380, // s_mov_b32 s6, 0
    ];
    for j in 0..d {
        for i in 0..k {
            let bit = j * k + i;
            words.push(0xBF0D_0000 | ((0x80 + bit % 32) << 8) | (bit / 32));
            words.push(0xBF85_0000 | (2 * (k - 1 - i) + 1));
        }
        words.push(0xBE86_0380 | (j + 1));
    }
    words.extend([
        0x7E00_0206, // v_mov_b32 v0, s6
        0xE070_0000,
        0x8002_0000,
        S_ENDPGM,
    ]);
    // group ids in s0..s2: bits 7,8,9 of rsrc2
    fspx_accc(&words_to_bytes(&words), 1 << 7 | 1 << 8 | 1 << 9, [64, 1, 1], true)
}

/// Deep per-lane diamond chain carrying many live SGPRs as SSA phis (LDS sink).
fn deep_sgpr(diamonds: u32, sgprs: u32) -> Vec<u8> {
    let mut w = Vec::new();
    for r in 10..10 + sgprs {
        w.push(0xBE80_0300 | (r << 16) | 0x81); // s_mov_b32 sr, 1
    }
    for k in 0..diamonds {
        let s = 10 + (k % sgprs);
        w.push(0x7D88_0084); // v_cmp_gt_u32 vcc_lo, 4, v0
        w.push(0xBE88_3C6A); // s_and_saveexec_b32 s8, vcc_lo
        w.push(0xBF88_0001); // s_cbranch_execz +1
        w.push(0x8000_8100 | (s << 16) | s); // s_add_u32 ss, ss, 1
        w.push(0xBEFE_0308); // s_mov_b32 exec_lo, s8
    }
    w.push(0x7E00_020A); // v_mov_b32 v0, s10
    for r in 11..10 + sgprs {
        w.push(0x4A00_0000 | r); // v_add_nc_u32 v0, sr, v0
    }
    w.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    w.extend([0xD834_0000, 0x0000_0002]); // ds_write_b32 v2, v0
    w.push(S_ENDPGM);
    // bit 15: LDS enabled (as lower.rs deep SGPR test)
    fspx_accc(&words_to_bytes(&w), 1 << 15, [64, 1, 1], true)
}

fn fingerprint(h: &HostShader) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut s = std::collections::hash_map::DefaultHasher::new();
    h.dxil.hash(&mut s);
    format!("{:?}", h.user_data).hash(&mut s);
    h.root_cbvs.hash(&mut s);
    h.root_srvs.hash(&mut s);
    h.root_uavs.hash(&mut s);
    h.memory.hash(&mut s);
    h.memory_writes.hash(&mut s);
    h.stage.hash(&mut s);
    s.finish()
}

fn median_ns(samples: &mut [u64]) -> u64 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn bench(label: &str, container: &[u8], batch: u32) {
    let warm = emit::translate(container).unwrap_or_else(|e| panic!("{label}: {e}"));
    let fp = fingerprint(&warm);
    let _ = take_lower_timing();

    let mut translate_ns = [0u64; 9];
    let mut fill_ns = [0u64; 9];
    let mut live_ns = [0u64; 9];
    let mut lower_ns = [0u64; 9];
    let mut dead_calls = 0u64;
    let mut never_calls = 0u64;

    for i in 0..9 {
        let start = Instant::now();
        for _ in 0..batch {
            let h = emit::translate(black_box(container)).unwrap();
            assert_eq!(fingerprint(&h), fp, "{label}: output drifted");
            black_box(h);
        }
        let t = take_lower_timing();
        translate_ns[i] = start.elapsed().as_nanos() as u64 / u64::from(batch);
        fill_ns[i] = t.fill_phis_ns / u64::from(batch);
        live_ns[i] = t.live_edges_ns / u64::from(batch);
        lower_ns[i] = t.lower_ns / u64::from(batch);
        dead_calls = t.dead_on_edge_calls / u64::from(batch);
        never_calls = t.never_taken_calls / u64::from(batch);
    }

    println!(
        "{label}: translate={}ns lower={}ns fill_phis={}ns live_edges={}ns \
         (rest_lower={}ns) dead_on_edge/call≈{dead_calls} never_taken/call≈{never_calls} fp={fp:#x}",
        median_ns(&mut translate_ns),
        median_ns(&mut lower_ns),
        median_ns(&mut fill_ns),
        median_ns(&mut live_ns),
        median_ns(&mut lower_ns).saturating_sub(median_ns(&mut fill_ns)),
    );
}

fn main() {
    let fixtures: [(&str, Vec<u8>, u32); 4] = [
        ("straight", straight(), 64),
        ("diamond", diamond(), 64),
        ("joins_8x4", many_joins(8, 4), 16),
        ("deep_sgpr_80x16", deep_sgpr(80, 16), 8),
    ];
    if let Ok(only) = std::env::var("VICTORY_BENCH_ONLY") {
        let rounds: u32 = std::env::var("VICTORY_BENCH_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let (label, c, batch) = fixtures.iter().find(|(l, ..)| *l == only.as_str()).expect("unknown fixture");
        for _ in 0..rounds {
            bench(label, c, *batch);
        }
        return;
    }
    for (label, c, batch) in &fixtures {
        bench(label, c, *batch);
    }
}
