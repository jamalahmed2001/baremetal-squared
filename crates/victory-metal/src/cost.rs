//! Offline compute cost probe (`victory-metal --cost <container> …`): timings and counts only.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::*;
use std::path::Path;
use std::ptr::NonNull;
use victory_backend::backend::{RootLayout, RootParam};
use victory_shader::emit::{
    HostShader, MEMORY_SPACE, Options, ROOT_CBV_SPACE, USER_DATA_SPACE, translate_with,
};
use victory_shader::native::{HwStage, ResourceType, RootType, StageIo, UsedResource};
use victory_shader::{Container, FourCC};

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;
type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const NOOP_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void noop(device atomic_uint* counter [[buffer(0)]],
                 uint tid [[thread_position_in_grid]]) {
    if (tid == 0) { atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed); }
}
"#;

/// RGBA16Float bytes/texel (containers name `dw8` texture descriptors, not DXGI format).
const TEX_BYTES_PER_PIXEL: usize = 8;
/// Assumed per-thread buffer element when sizing real buffer UAVs/SRVs.
const BUF_ELEM_BYTES: usize = 16;
/// Root/table CBV footprint used for traffic accounting (counts only).
const CBV_BYTES: usize = 64 * 1024;

/// `--uav-tex`: fixed WxH, or `auto` (derive from groups×tpg).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UavTexMode {
    Fixed([usize; 2]),
    Auto,
}

/// `--cbv-fill`: what to write into each root CBV's scratch slice (default: leave zeros).
#[derive(Clone, Debug, PartialEq, Eq)]
enum CbvFill {
    /// Shared-buffer zeros (Metal `newBuffer` default).
    Zero,
    /// Every dword = `v` (probe for `do { } while (--n)` / trip-count fields).
    Dword(u32),
    /// Dwords 0,1,2,… across the slice.
    Inc,
    /// Explicit little-endian u32 words (from a captured `root CBV values` line); repeats if short.
    Words(Vec<u32>),
}

impl CbvFill {
    fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("zero") {
            Some(Self::Zero)
        } else if s.eq_ignore_ascii_case("inc") {
            Some(Self::Inc)
        } else if let Some(rest) = s.strip_prefix("u32:") {
            rest.parse().ok().map(Self::Dword)
        } else if let Some(rest) = s
            .strip_prefix("words:")
            .or_else(|| s.strip_prefix("hex:"))
        {
            let words: Option<Vec<u32>> = rest
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|p| !p.is_empty())
                .map(|p| u32::from_str_radix(p.trim_start_matches("0x"), 16).ok())
                .collect();
            words.filter(|w| !w.is_empty()).map(Self::Words)
        } else if let Ok(v) = s.parse::<u32>() {
            Some(Self::Dword(v))
        } else {
            None
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Zero => "zero".into(),
            Self::Dword(v) => format!("u32:{v}"),
            Self::Inc => "inc".into(),
            Self::Words(w) => format!("words:{}…(n={})", w.first().map(|v| format!("{v:x}")).unwrap_or_default(), w.len()),
        }
    }

    /// Fill `bytes` (a CBV view into shared scratch). Counts / pattern only.
    fn apply(&self, bytes: &mut [u8]) {
        match self {
            Self::Zero => {}
            Self::Dword(v) => {
                let b = v.to_le_bytes();
                for chunk in bytes.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&b);
                }
            }
            Self::Inc => {
                for (i, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                    chunk.copy_from_slice(&(i as u32).to_le_bytes());
                }
            }
            Self::Words(w) => {
                for (i, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                    let v = w.get(i).copied().unwrap_or(0);
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
}

/// `--buf-fill`: table UAV/SRV scratch pattern (hangers spin until a loaded dword == 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufFill {
    Zero,
    Dword(u32),
}

impl BufFill {
    fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("zero") {
            Some(Self::Zero)
        } else if let Some(rest) = s.strip_prefix("u32:") {
            rest.parse().ok().map(Self::Dword)
        } else if let Ok(v) = s.parse::<u32>() {
            Some(Self::Dword(v))
        } else {
            None
        }
    }

    fn label(self) -> String {
        match self {
            Self::Zero => "zero".into(),
            Self::Dword(v) => format!("u32:{v}"),
        }
    }

    fn apply(self, bytes: &mut [u8]) {
        match self {
            Self::Zero => {}
            Self::Dword(v) => {
                let b = v.to_le_bytes();
                for chunk in bytes.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&b);
                }
            }
        }
    }
}

fn parse_dim3(s: &str) -> Option<[usize; 3]> {
    let mut it = s.split(['x', 'X', ',']).filter(|p| !p.is_empty());
    let a = it.next()?.parse().ok()?;
    let b = it.next()?.parse().ok()?;
    let c = it.next()?.parse().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some([a, b, c])
}

/// 2D tpg → groups×tpg; landscape 1D-tpg grids → √(tpg) tiles; tall/1D grids → `[1,1]`.
fn tex_extent_for(groups: [usize; 3], tpg: [usize; 3]) -> [usize; 2] {
    let product = (tpg[0] * tpg[1] * tpg[2]).max(1);
    if tpg[1] > 1 || tpg[2] > 1 {
        [
            groups[0].max(1) * tpg[0].max(1),
            groups[1].max(1) * tpg[1].max(1),
        ]
    } else if groups[1] > 1 && groups[0] >= groups[1] {
        let side = ((product as f64).sqrt().round() as usize).max(1);
        [groups[0].max(1) * side, groups[1].max(1) * side]
    } else {
        [1, 1]
    }
}

fn buf_bytes_for(threads: usize) -> usize {
    (threads.max(1) * BUF_ELEM_BYTES).max(64 * 1024)
}

/// Footprint if each declared table entry is touched once (upper bound, not a counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Traffic {
    bytes_read: usize,
    bytes_written: usize,
    tex_w: usize,
    tex_h: usize,
    buf_bytes: usize,
    n_tex_srv: usize,
    n_tex_uav: usize,
    n_buf_srv: usize,
    n_buf_uav: usize,
    n_cbv: usize,
}

fn traffic_for(
    used: &[UsedResource],
    table_entries: &[(u8, u32)],
    root_cbvs: usize,
    groups: [usize; 3],
    tpg: [usize; 3],
    tex_override: Option<[usize; 2]>,
) -> Traffic {
    let [tex_w, tex_h] = tex_override.unwrap_or_else(|| tex_extent_for(groups, tpg));
    let threads = groups[0] * groups[1] * groups[2] * tpg[0] * tpg[1] * tpg[2];
    let buf_bytes = buf_bytes_for(threads);
    let tex_bytes = tex_w.saturating_mul(tex_h).saturating_mul(TEX_BYTES_PER_PIXEL);

    let mut n_tex_srv = 0usize;
    let mut n_tex_uav = 0usize;
    let mut n_buf_srv = 0usize;
    let mut n_buf_uav = 0usize;
    let mut n_cbv = root_cbvs;
    // Per table slot: how many used SRV/UAV rows, and the dominant (last-seen) shape for fill.
    let mut used_on_slot = [0usize; 16];
    let mut fill_tex = [false; 16];
    let mut fill_uav = [false; 16];

    for u in used {
        match u.kind {
            ResourceType::Cbv => {
                // Root CBVs are already in `root_cbvs`; only table CBVs add more.
                if u.root == RootType::Table {
                    n_cbv += 1;
                }
                continue;
            }
            ResourceType::Sampler | ResourceType::Other(_) => continue,
            ResourceType::Srv | ResourceType::Uav => {}
        }
        if u.root != RootType::Table {
            continue;
        }
        let s = u.slot as usize;
        if s >= used_on_slot.len() {
            continue;
        }
        let is_uav = matches!(u.kind, ResourceType::Uav);
        let is_tex = u.dwords >= 8;
        used_on_slot[s] += 1;
        fill_tex[s] = is_tex;
        fill_uav[s] = is_uav;
        match (is_tex, is_uav) {
            (true, true) => n_tex_uav += 1,
            (true, false) => n_tex_srv += 1,
            (false, true) => n_buf_uav += 1,
            (false, false) => n_buf_srv += 1,
        }
    }

    // One used row for a wide table (e.g. slot0×12 UAV) → count the full width as touchable.
    for &(slot, count) in table_entries {
        let s = slot as usize;
        if s >= used_on_slot.len() || used_on_slot[s] != 1 {
            continue;
        }
        let extra = (count as usize).saturating_sub(1);
        match (fill_tex[s], fill_uav[s]) {
            (true, true) => n_tex_uav += extra,
            (true, false) => n_tex_srv += extra,
            (false, true) => n_buf_uav += extra,
            (false, false) => n_buf_srv += extra,
        }
    }

    let bytes_read = n_tex_srv.saturating_mul(tex_bytes)
        + n_buf_srv.saturating_mul(buf_bytes)
        + n_cbv.saturating_mul(CBV_BYTES);
    let bytes_written =
        n_tex_uav.saturating_mul(tex_bytes) + n_buf_uav.saturating_mul(buf_bytes);
    Traffic {
        bytes_read,
        bytes_written,
        tex_w,
        tex_h,
        buf_bytes,
        n_tex_srv,
        n_tex_uav,
        n_buf_srv,
        n_buf_uav,
        n_cbv,
    }
}

fn threads_of(dxil: &[u8]) -> Option<[usize; 3]> {
    let container = Container::parse(dxil).ok()?;
    let part = container.part(FourCC::PSV0)?;
    if u32::from_le_bytes(part.data.get(..4)?.try_into().ok()?) < 48 {
        return None;
    }
    let d = part.data.get(40..52)?;
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
    Some([n(0), n(1), n(2)]).filter(|t| t.iter().all(|&n| n > 0))
}

fn layout_of(shader: &HostShader) -> Option<RootLayout> {
    let mut params = Vec::new();
    let dwords = shader.user_data_dwords();
    if dwords > 0 {
        params.push(RootParam::Constants {
            register: 0,
            space: USER_DATA_SPACE,
            dwords,
        });
    }
    for &r in &shader.root_cbvs {
        params.push(RootParam::Cbv {
            register: u32::from(r),
            space: ROOT_CBV_SPACE,
        });
    }
    for &r in &shader.root_srvs {
        params.push(RootParam::Srv {
            register: u32::from(r),
            space: ROOT_CBV_SPACE,
        });
    }
    for &r in &shader.root_uavs {
        params.push(RootParam::Uav {
            register: u32::from(r),
            space: ROOT_CBV_SPACE,
        });
    }
    if shader.memory {
        params.push(RootParam::Srv {
            register: 0,
            space: MEMORY_SPACE,
        });
    }
    if shader.view_addresses {
        params.push(RootParam::Srv {
            register: 1,
            space: MEMORY_SPACE,
        });
    }
    let static_samplers: Vec<[u32; 10]> = shader
        .static_samplers
        .iter()
        .map(|s| {
            let [u, v, w] = s.address;
            [
                s.filter_for_host(false),
                u,
                v,
                w,
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                s.border,
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        })
        .collect();
    (!params.is_empty() || !static_samplers.is_empty()).then(|| RootLayout {
        params,
        bounds_checked: true,
        static_samplers,
    })
}

/// Rough GFX10 control-flow tallies from the native word stream (counts only).
fn flow_counts(code: &[u8]) -> (usize, usize, usize) {
    let words = code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut branches = 0usize;
    let mut back_edges = 0usize;
    let mut barriers = 0usize;
    let mut i = 0usize;
    while i < words.len() {
        let w = words[i];
        // s_barrier: 0xBF8A0000 (SOPP op 10); also accept with imm.
        if w & 0xFFFF_0000 == 0xBF8A_0000 {
            barriers += 1;
            i += 1;
            continue;
        }
        // SOPP branches: s_branch / s_cbranch_* — high byte 0xBF, SOPP encoding.
        if w & 0xFF80_0000 == 0xBF80_0000 {
            let op = (w >> 16) & 0x7F;
            // 2 = s_branch, 4..14 roughly conditional branches in GFX10.
            if op == 2 || (4..=22).contains(&op) {
                branches += 1;
                let simm = w as i16;
                if simm < 0 {
                    back_edges += 1;
                }
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    (branches, back_edges, barriers)
}

fn load_metallib(dev: &Dev, lib: &[u8], name: &str) -> Result<Pso, String> {
    let path = std::env::temp_dir().join(format!("victory-cost-{name}-{}.metallib", std::process::id()));
    std::fs::write(&path, lib).map_err(|e| e.to_string())?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(path.to_str().unwrap()));
    let l = dev
        .newLibraryWithURL_error(&url)
        .map_err(|e| e.localizedDescription().to_string())?;
    let _ = std::fs::remove_file(&path);
    let fname = l
        .functionNames()
        .iter()
        .next()
        .ok_or_else(|| "empty metallib".to_string())?;
    let f = l
        .newFunctionWithName(&fname)
        .ok_or_else(|| "missing function".to_string())?;
    dev.newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| e.localizedDescription().to_string())
}

fn noop_pso(dev: &Dev) -> Result<Pso, String> {
    let l = dev
        .newLibraryWithSource_options_error(&NSString::from_str(NOOP_MSL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let f = l
        .newFunctionWithName(&NSString::from_str("noop"))
        .ok_or_else(|| "noop missing".to_string())?;
    dev.newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| e.localizedDescription().to_string())
}

fn wait_completed(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    timeout_ms: Option<u64>,
) -> Result<(), String> {
    let Some(limit) = timeout_ms else {
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            return Err(err.localizedDescription().to_string());
        }
        return Ok(());
    };
    let start = std::time::Instant::now();
    loop {
        match cb.status() {
            MTLCommandBufferStatus::Completed => {
                if let Some(err) = cb.error() {
                    return Err(err.localizedDescription().to_string());
                }
                return Ok(());
            }
            MTLCommandBufferStatus::Error => {
                return Err(cb
                    .error()
                    .map(|e| e.localizedDescription().to_string())
                    .unwrap_or_else(|| "command buffer error".into()));
            }
            _ => {
                if start.elapsed().as_millis() as u64 >= limit {
                    return Err(format!("TIMEOUT after {limit} ms (GPU still running)"));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
}

fn time_dispatch(
    q: &Queue,
    pso: &Pso,
    groups: [usize; 3],
    tpg: [usize; 3],
    timeout_ms: Option<u64>,
    setup: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
) -> Result<f64, String> {
    let cb = q.commandBuffer().ok_or("no command buffer")?;
    let e = cb.computeCommandEncoder().ok_or("no encoder")?;
    e.setComputePipelineState(pso);
    setup(&e);
    e.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: groups[0],
            height: groups[1],
            depth: groups[2],
        },
        MTLSize {
            width: tpg[0],
            height: tpg[1],
            depth: tpg[2],
        },
    );
    e.endEncoding();
    cb.commit();
    wait_completed(&cb, timeout_ms)?;
    Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
}

/// N dispatches in one encoder, optional `memoryBarrierWithScope(Buffers)` between each.
/// Times dependency serialisation the host inserts around gates (counts / ms only).
fn time_serial_chain(
    q: &Queue,
    pso: &Pso,
    groups: [usize; 3],
    tpg: [usize; 3],
    n: usize,
    barrier_between: bool,
    timeout_ms: Option<u64>,
    setup: impl Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
) -> Result<f64, String> {
    let cb = q.commandBuffer().ok_or("no command buffer")?;
    let e = cb.computeCommandEncoder().ok_or("no encoder")?;
    e.setComputePipelineState(pso);
    for i in 0..n {
        if i > 0 && barrier_between {
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        setup(&e);
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups[0],
                height: groups[1],
                depth: groups[2],
            },
            MTLSize {
                width: tpg[0],
                height: tpg[1],
                depth: tpg[2],
            },
        );
    }
    e.endEncoding();
    cb.commit();
    wait_completed(&cb, timeout_ms)?;
    Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
}

fn stats(label: &str, mut ms: Vec<f64>) {
    ms.sort_by(|a, b| a.total_cmp(b));
    let n = ms.len();
    let mean = ms.iter().sum::<f64>() / n as f64;
    println!(
        "  {label:<40} min {:8.3}  p50 {:8.3}  p99 {:8.3}  mean {:8.3} ms  (n={n})",
        ms[0],
        ms[n / 2],
        ms[(n * 99).min(n * 100 - 1) / 100],
        mean
    );
}

fn hash_prefix(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("?")
        .trim_start_matches("compute_")
        .chars()
        .take(16)
        .collect()
}

/// `IRDescriptorTableEntry` size (gpuVA, textureViewID, metadata).
const ENTRY: usize = 24;

fn probe_one(
    path: &Path,
    group_shapes: &[[usize; 3]],
    tpg_override: Option<[usize; 3]>,
    iters: usize,
    uav_tex: Option<UavTexMode>,
    cbv_fill: CbvFill,
    buf_fill: BufFill,
    timeout_ms: Option<u64>,
    serial_n: Option<(usize, bool)>,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let hash = hash_prefix(path);
    let container_bytes = bytes.len();

    let native = {
        let c = Container::parse(&bytes).map_err(|e| e.to_string())?;
        let dxil = c
            .part(FourCC::DXIL)
            .or(c.part(FourCC::ACCC))
            .ok_or("no DXIL/ACCC part")?;
        victory_shader::native_programs(dxil.data)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|p| matches!(p.stage, HwStage::Cs))
            .ok_or("no compute program")?
    };
    let native_threads = match &native.io {
        StageIo::Cs(cs) => cs.threads,
        _ => [0; 3],
    };
    let (branches, back_edges, native_barriers) = flow_counts(&native.code);
    let code_dwords = native.code.len() / 4;

    let options = Options {
        wave32_host: true,
        zero_copy_memory: true,
        ..Options::default()
    };
    let shader = translate_with(&bytes, options).map_err(|e| e.to_string())?;
    let tpg = tpg_override
        .or_else(|| threads_of(&shader.dxil))
        .unwrap_or([
            native_threads[0] as usize,
            native_threads[1] as usize,
            native_threads[2] as usize,
        ]);
    let layout = layout_of(&shader);

    println!("hash={hash}");
    println!(
        "  container_bytes={container_bytes} dxil_bytes={} native_code_dwords={code_dwords} vgprs={} wave64={}",
        shader.dxil.len(),
        native.vgprs,
        native.wave64
    );
    println!(
        "  native_threads={}x{}x{} dxil_tpg={}x{}x{} product={}",
        native_threads[0],
        native_threads[1],
        native_threads[2],
        tpg[0],
        tpg[1],
        tpg[2],
        tpg[0] * tpg[1] * tpg[2]
    );
    println!(
        "  flow: branches={branches} back_edges={back_edges} native_s_barrier≈{native_barriers}"
    );
    let (lds_bytes, user_sgprs, thread_id_vgprs) = match &native.io {
        StageIo::Cs(cs) => (cs.lds_bytes(), cs.user_sgprs(), cs.thread_id_vgprs()),
        _ => (0, 0, 0),
    };
    println!(
        "  host: memory={} heap={} heap_writes={} view_addresses={} view_marks={} root_cbvs={} root_srvs={} root_uavs={} user_data_dwords={} table_slots={}",
        shader.memory,
        shader.heap,
        shader.heap_writes,
        shader.view_addresses,
        shader.view_marks,
        shader.root_cbvs.len(),
        shader.root_srvs.len(),
        shader.root_uavs.len(),
        shader.user_data_dwords(),
        shader.table_entries.len()
    );
    println!(
        "  native_cs: user_sgprs={user_sgprs} thread_id_vgprs={thread_id_vgprs} lds_bytes={lds_bytes}"
    );
    if !shader.table_entries.is_empty() {
        let slots: Vec<String> = shader
            .table_entries
            .iter()
            .map(|(s, n)| format!("slot{s}×{n}"))
            .collect();
        println!("  table_entries: {}", slots.join(" "));
    }
    if !native.layout.is_empty() {
        let params: Vec<String> = native
            .layout
            .iter()
            .map(|p| {
                format!(
                    "root{}:{:?}:reg{}:sgprs{}:ud{}",
                    p.slot, p.root, p.base_register, p.sgprs, p.user_data
                )
            })
            .collect();
        println!("  layout: {}", params.join(" "));
    }
    if !native.used.is_empty() {
        let used: Vec<String> = native
            .used
            .iter()
            .map(|u| {
                format!(
                    "{:?}@slot{}:lb{}:str{}:dw{}:{:?}",
                    u.kind, u.slot, u.lower_bound, u.stride, u.dwords, u.root
                )
            })
            .collect();
        println!("  used: {}", used.join(" "));
    }
    if !shader.user_data.is_empty() {
        let ud: Vec<String> = shader
            .user_data
            .iter()
            .map(|u| format!("i{}:slot{}:{:?}:d{}", u.index, u.slot, u.root, u.dword))
            .collect();
        println!("  user_data: {}", ud.join(" "));
    }

    let msc = victory_metal::msc::Msc::open_default();
    let (stage, lib) = msc
        .convert_with(&shader.dxil, None, layout.as_ref(), false)
        .map_err(|e| e.to_string())?;
    println!("  msc: stage={stage} metallib_bytes={}", lib.len());

    let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    println!("  device={}", dev.name());
    let pso = load_metallib(&dev, &lib, &hash)?;
    let max_tg = pso.maxTotalThreadsPerThreadgroup();
    let static_tg = pso.staticThreadgroupMemoryLength();
    let occupancy_groups = max_tg / (tpg[0] * tpg[1] * tpg[2]).max(1);
    println!(
        "  pso: maxTotalThreadsPerThreadgroup={max_tg} staticThreadgroupMemoryLength={static_tg} occupancy_slots≈{occupancy_groups}"
    );
    if max_tg < tpg[0] * tpg[1] * tpg[2] {
        return Err(format!(
            "tpg product {} exceeds maxTotalThreadsPerThreadgroup {max_tg}",
            tpg[0] * tpg[1] * tpg[2]
        ));
    }

    // Scratch: large shared buffer for root views + noop counter. Counts only unless `--cbv-fill`.
    let scratch_bytes = 256 * 1024 * 1024usize;
    let scratch = dev
        .newBufferWithLength_options(scratch_bytes, MTLResourceOptions::StorageModeShared)
        .ok_or("scratch alloc")?;
    let gpu = scratch.gpuAddress();
    println!(
        "  cbv_fill={} buf_fill={} timeout_ms={}",
        cbv_fill.label(),
        buf_fill.label(),
        timeout_ms
            .map(|ms| ms.to_string())
            .unwrap_or_else(|| "none".into())
    );

    // Optional real-sized texture + buffer traffic (`--uav-tex WxH|auto`).
    // Buffers are sized to threads×16 B (min 64 KiB) per table entry; textures are RGBA16F.
    let first_groups = group_shapes.first().copied().unwrap_or([1, 1, 1]);
    let (uav_tex_obj, heap_buf, real_bufs) = if let Some(mode) = uav_tex {
        let [w, h] = match mode {
            UavTexMode::Fixed(wh) => wh,
            UavTexMode::Auto => tex_extent_for(first_groups, tpg),
        };
        let threads = first_groups[0]
            * first_groups[1]
            * first_groups[2]
            * tpg[0]
            * tpg[1]
            * tpg[2];
        let slice = buf_bytes_for(threads);

        let td = MTLTextureDescriptor::new();
        td.setPixelFormat(MTLPixelFormat::RGBA16Float);
        td.setTextureType(MTLTextureType::Type2D);
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        // SAFETY: nonzero dimensions from the caller / auto extent.
        unsafe {
            td.setWidth(w.max(1));
            td.setHeight(h.max(1));
        }
        let tex = dev
            .newTextureWithDescriptor(&td)
            .ok_or("uav-tex alloc")?;
        let tex_id = {
            let id = tex.gpuResourceID();
            // MTLResourceID is a 64-bit handle on Apple Silicon.
            unsafe { std::mem::transmute::<_, u64>(id) }
        };

        // Heap must cover every table register the shader can index.
        let mut max_lb = native
            .used
            .iter()
            .map(|u| u.lower_bound as usize)
            .max()
            .unwrap_or(0);
        for (slot, count) in &shader.table_entries {
            let base = native
                .layout
                .iter()
                .find(|p| p.slot == *slot && p.root == RootType::Table)
                .map(|p| p.base_register as usize)
                .unwrap_or(0);
            max_lb = max_lb.max(base.saturating_add(*count as usize).saturating_sub(1));
        }
        let heap_len = (max_lb + 1).max(1) * ENTRY;
        let heap = dev
            .newBufferWithLength_options(heap_len, MTLResourceOptions::StorageModeShared)
            .ok_or("uav-tex heap alloc")?;

        // One real buffer per heap index that is buffer-shaped (kept alive for the probe).
        let mut real_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        let mut buf_gpu: Vec<(usize, u64, usize)> = Vec::new();

        // Classify each used lower_bound, then flood-fill table widths.
        let mut is_tex = vec![false; max_lb + 1];
        let mut is_buf = vec![false; max_lb + 1];
        for u in &native.used {
            if u.root != RootType::Table {
                continue;
            }
            let i = u.lower_bound as usize;
            if i > max_lb {
                continue;
            }
            if u.dwords >= 8 {
                is_tex[i] = true;
            } else if matches!(u.kind, ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv)
            {
                is_buf[i] = true;
            }
        }
        for (slot, count) in &shader.table_entries {
            let base = native
                .layout
                .iter()
                .find(|p| p.slot == *slot && p.root == RootType::Table)
                .map(|p| p.base_register as usize)
                .unwrap_or(0);
            let range = base..base + *count as usize;
            let marked = range
                .clone()
                .filter(|&i| i < is_tex.len() && (is_tex[i] || is_buf[i]))
                .count();
            // Only flood-fill unmarked indices when the slot has a single used shape.
            if marked != 1 {
                continue;
            }
            let sample = range
                .clone()
                .find(|&i| i < is_tex.len() && (is_tex[i] || is_buf[i]))
                .unwrap();
            let tex = is_tex[sample];
            let buf = is_buf[sample];
            for i in range {
                if i >= is_tex.len() || is_tex[i] || is_buf[i] {
                    continue;
                }
                if tex {
                    is_tex[i] = true;
                }
                if buf {
                    is_buf[i] = true;
                }
            }
        }

        for i in 0..=max_lb {
            if is_buf[i] && !is_tex[i] {
                let b = dev
                    .newBufferWithLength_options(slice, MTLResourceOptions::StorageModeShared)
                    .ok_or("real buf alloc")?;
                if !matches!(buf_fill, BufFill::Zero) {
                    // SAFETY: shared buffer; exclusive to this probe.
                    unsafe {
                        let ptr = b.contents().as_ptr().cast::<u8>();
                        let bytes = std::slice::from_raw_parts_mut(ptr, slice);
                        buf_fill.apply(bytes);
                    }
                }
                buf_gpu.push((i, b.gpuAddress(), slice));
                real_bufs.push(b);
            }
        }

        // SAFETY: shared heap; each entry is three u64 words.
        unsafe {
            let base = heap.contents().as_ptr().cast::<u64>();
            for i in 0..=max_lb {
                let p = base.add(i * ENTRY / 8);
                if is_tex[i] {
                    *p = 0;
                    *p.add(1) = tex_id;
                    *p.add(2) = 0;
                } else if let Some((_, addr, len)) = buf_gpu.iter().find(|(idx, _, _)| *idx == i) {
                    *p = *addr;
                    *p.add(1) = 0;
                    *p.add(2) = *len as u64;
                } else {
                    let addr =
                        gpu + ((i * slice) % scratch_bytes.saturating_sub(slice)) as u64;
                    *p = addr;
                    *p.add(1) = 0;
                    *p.add(2) = slice as u64;
                }
            }
        }
        let tr = traffic_for(
            &native.used,
            &shader.table_entries,
            shader.root_cbvs.len(),
            first_groups,
            tpg,
            Some([w.max(1), h.max(1)]),
        );
        println!(
            "  uav_tex={}x{} (RGBA16F) buf_slice={}B heap_entries≈{} real_bufs={} traffic: read≈{:.2}MiB write≈{:.2}MiB (tex_srv={} tex_uav={} buf_srv={} buf_uav={} cbv={})",
            w.max(1),
            h.max(1),
            slice,
            max_lb + 1,
            real_bufs.len(),
            tr.bytes_read as f64 / (1024.0 * 1024.0),
            tr.bytes_written as f64 / (1024.0 * 1024.0),
            tr.n_tex_srv,
            tr.n_tex_uav,
            tr.n_buf_srv,
            tr.n_buf_uav,
            tr.n_cbv
        );
        (Some(tex), Some(heap), real_bufs)
    } else {
        (None, None, Vec::new())
    };

    // Argument buffer: user-data zeros (with table bases when a heap is bound), then root views.
    let mut ab = Vec::<u8>::new();
    let dwords = shader.user_data_dwords() as usize;
    ab.extend(std::iter::repeat_n(0u8, dwords * 4));
    if let Some(heap) = &heap_buf {
        let heap_gpu = heap.gpuAddress();
        for u in &shader.user_data {
            if matches!(u.root, victory_shader::native::RootType::Table) {
                let at = (u.index as usize) * 4;
                if at + 8 <= ab.len() {
                    ab[at..at + 8].copy_from_slice(&heap_gpu.to_le_bytes());
                }
            }
        }
    }
    let view_count = shader.root_cbvs.len()
        + shader.root_srvs.len()
        + shader.root_uavs.len()
        + usize::from(shader.memory)
        + usize::from(shader.view_addresses);
    // Root CBV handles occupy the first `root_cbvs.len()` view slots (layout_of order).
    let root_cbv_views = shader.root_cbvs.len();
    for i in 0..view_count {
        while !ab.len().is_multiple_of(8) {
            ab.push(0);
        }
        // Distinct 64 KiB slices so bounds-checked views do not all alias one page.
        let offset = (i * 65536) % scratch_bytes.saturating_sub(65536);
        let addr = gpu + offset as u64;
        ab.extend(addr.to_le_bytes());
        if i < root_cbv_views && !matches!(cbv_fill, CbvFill::Zero) {
            // SAFETY: shared scratch; slice is inside the buffer and exclusive to this view.
            unsafe {
                let ptr = scratch.contents().as_ptr().cast::<u8>().add(offset);
                let slice = std::slice::from_raw_parts_mut(ptr, CBV_BYTES.min(65536));
                cbv_fill.apply(slice);
            }
        }
    }
    if ab.is_empty() {
        ab.resize(8, 0);
    }

    let nop = noop_pso(&dev)?;
    let q = dev.newCommandQueue().ok_or("no queue")?;

    let bind_real = |e: &ProtocolObject<dyn MTLComputeCommandEncoder>| {
        // SAFETY: setBytes copies `ab`.
        unsafe {
            e.setBytes_length_atIndex(
                NonNull::new(ab.as_ptr() as *mut _).unwrap(),
                ab.len(),
                2,
            );
        }
        e.useResource_usage(
            ProtocolObject::from_ref(&*scratch),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        if let Some(heap) = &heap_buf {
            // SAFETY: live heap buffer at the converter's heap bind points.
            unsafe {
                e.setBuffer_offset_atIndex(Some(heap), 0, 0);
                e.setBuffer_offset_atIndex(Some(heap), 0, 1);
            }
            e.useResource_usage(
                ProtocolObject::from_ref(&**heap),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        if let Some(tex) = &uav_tex_obj {
            e.useResource_usage(
                ProtocolObject::from_ref(&**tex),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        for b in &real_bufs {
            e.useResource_usage(
                ProtocolObject::from_ref(&**b),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
    };

    // Warmup once per shape so first-compile noise is out of the timings.
    // Skip real warmup when a timeout is set: a zero-CBV hang would burn the whole budget.
    for &groups in group_shapes {
        if timeout_ms.is_none() || !matches!(cbv_fill, CbvFill::Zero) {
            let _ = time_dispatch(&q, &pso, groups, tpg, timeout_ms, bind_real);
        }
        let _ = time_dispatch(&q, &nop, groups, tpg, timeout_ms, |e| {
            // SAFETY: scratch lives for the dispatch.
            unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
        });
    }

    if let Some((n, with_barrier)) = serial_n {
        let groups = group_shapes.first().copied().unwrap_or([1, 1, 1]);
        let mut bare = Vec::with_capacity(iters);
        let mut barred = Vec::with_capacity(iters);
        for _ in 0..iters {
            bare.push(time_serial_chain(
                &q,
                &nop,
                groups,
                tpg,
                n,
                false,
                timeout_ms,
                |e| {
                    // SAFETY: scratch lives for the CB.
                    unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
                },
            )?);
            if with_barrier {
                barred.push(time_serial_chain(
                    &q,
                    &nop,
                    groups,
                    tpg,
                    n,
                    true,
                    timeout_ms,
                    |e| {
                        unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
                    },
                )?);
            }
        }
        stats(&format!("serial noop x{n} (no barrier)"), bare.clone());
        if with_barrier {
            stats(&format!("serial noop x{n} (+Buffers barrier)"), barred.clone());
            let p50 = |mut v: Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let a = p50(bare);
            let b = p50(barred);
            println!(
                "  barrier tax≈{:.3} ms over {n} cmds ({:.3} us/cmd) — host gates use the same scope",
                b - a,
                ((b - a) / n.max(1) as f64) * 1000.0
            );
        }
    }

    for &groups in group_shapes {
        let product = groups[0] * groups[1] * groups[2];
        let threads = product * tpg[0] * tpg[1] * tpg[2];
        println!(
            "  shape groups={}x{}x{} ({} groups, {} threads)",
            groups[0], groups[1], groups[2], product, threads
        );
        let mut real = Vec::with_capacity(iters);
        let mut noop = Vec::with_capacity(iters);
        let mut real_err = None;
        for _ in 0..iters {
            match time_dispatch(&q, &pso, groups, tpg, timeout_ms, bind_real) {
                Ok(ms) => real.push(ms),
                Err(e) => {
                    real_err = Some(e);
                    break;
                }
            }
        }
        for _ in 0..iters {
            noop.push(time_dispatch(&q, &nop, groups, tpg, timeout_ms, |e| {
                // SAFETY: scratch lives for the dispatch.
                unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
            })?);
        }
        match real_err {
            Some(e) => println!("  real: FAILED {e}"),
            None if !real.is_empty() => {
                stats(
                    &format!("real {}x{}x{}", groups[0], groups[1], groups[2]),
                    real.clone(),
                );
                let p50 = {
                    let mut v = real;
                    v.sort_by(|a, b| a.total_cmp(b));
                    v[v.len() / 2]
                };
                if product > 0 {
                    println!(
                        "  real per-group≈{:.3} us  per-thread≈{:.3} ns",
                        p50 * 1000.0 / product as f64,
                        p50 * 1e6 / threads as f64
                    );
                }
                if uav_tex.is_some() {
                    let tex_override = match uav_tex {
                        Some(UavTexMode::Fixed(wh)) => Some(wh),
                        Some(UavTexMode::Auto) => Some(tex_extent_for(groups, tpg)),
                        None => None,
                    };
                    let tr = traffic_for(
                        &native.used,
                        &shader.table_entries,
                        shader.root_cbvs.len(),
                        groups,
                        tpg,
                        tex_override,
                    );
                    let total = (tr.bytes_read + tr.bytes_written) as f64;
                    let gbs = if p50 > 0.0 {
                        total / (p50 * 1e-3) / 1e9
                    } else {
                        0.0
                    };
                    println!(
                        "  traffic: read≈{:.2}MiB write≈{:.2}MiB total≈{:.2}MiB  ⇒ {:.1} GB/s @ p50 (footprint once)",
                        tr.bytes_read as f64 / (1024.0 * 1024.0),
                        tr.bytes_written as f64 / (1024.0 * 1024.0),
                        total / (1024.0 * 1024.0),
                        gbs
                    );
                }
            }
            None => {}
        }
        stats(
            &format!("noop {}x{}x{}", groups[0], groups[1], groups[2]),
            noop,
        );
    }
    Ok(())
}

/// Offline: N separate no-op dispatches vs one ICB execute of N commands (counts/ms only).
pub fn run_icb(args: &[String]) {
    let mut n = 256usize;
    let mut iters = 16usize;
    let mut groups = [5usize, 5, 33];
    let mut tpg = [64usize, 1, 1];
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--n" => {
                i += 1;
                n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--n needs N");
                    std::process::exit(2);
                });
            }
            "--iters" => {
                i += 1;
                iters = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--iters needs N");
                    std::process::exit(2);
                });
            }
            "--groups" => {
                i += 1;
                groups = args
                    .get(i)
                    .and_then(|s| parse_dim3(s))
                    .unwrap_or_else(|| {
                        eprintln!("--groups needs WxHxD");
                        std::process::exit(2);
                    });
            }
            "--tpg" => {
                i += 1;
                tpg = args
                    .get(i)
                    .and_then(|s| parse_dim3(s))
                    .unwrap_or_else(|| {
                        eprintln!("--tpg needs XxYxZ");
                        std::process::exit(2);
                    });
            }
            s => {
                eprintln!("unknown flag {s}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if let Err(e) = probe_icb(n, iters, groups, tpg) {
        eprintln!("icb-cost FAILED: {e}");
        std::process::exit(1);
    }
}

fn probe_icb(n: usize, iters: usize, groups: [usize; 3], tpg: [usize; 3]) -> Result<(), String> {
    let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    println!(
        "icb-cost n={n} iters={iters} groups={}x{}x{} tpg={}x{}x{} device={}",
        groups[0], groups[1], groups[2], tpg[0], tpg[1], tpg[2], dev.name()
    );
    let nop = noop_pso_icb(&dev)?;
    let q = dev.newCommandQueue().ok_or("no queue")?;
    let scratch = dev
        .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
        .ok_or("scratch")?;

    // Match the host's per-record encode: rebind pipeline + buffer each dispatch (the floor the
    // world pays), vs one bind + one ICB execute.
    let time_n_separate = || -> Result<f64, String> {
        let cb = q.commandBuffer().ok_or("no cb")?;
        let e = cb.computeCommandEncoder().ok_or("no enc")?;
        for _ in 0..n {
            e.setComputePipelineState(&nop);
            // SAFETY: scratch lives for the CB.
            unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
            e.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: groups[0], height: groups[1], depth: groups[2] },
                MTLSize { width: tpg[0], height: tpg[1], depth: tpg[2] },
            );
        }
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            return Err(err.localizedDescription().to_string());
        }
        Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
    };

    let time_icb = || -> Result<f64, String> {
        let icb = victory_metal::icb::make_compute_icb(&dev, n)?;
        let bufs = [(ProtocolObject::from_ref(&*scratch), 0usize, 0usize)];
        let binds: Vec<_> = (0..n)
            .map(|_| victory_metal::icb::DirectBind {
                groups,
                buffers: &bufs,
            })
            .collect();
        victory_metal::icb::encode_direct_dispatches_bound(&icb, &binds, tpg);
        let cb = q.commandBuffer().ok_or("no cb")?;
        let e = cb.computeCommandEncoder().ok_or("no enc")?;
        e.setComputePipelineState(&nop);
        e.useResource_usage(
            ProtocolObject::from_ref(&*scratch),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        victory_metal::icb::execute(&e, &icb, n);
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            return Err(err.localizedDescription().to_string());
        }
        Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
    };

    // Warmup.
    let _ = time_n_separate()?;
    let _ = time_icb()?;

    let mut separate = Vec::with_capacity(iters);
    let mut icb_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        separate.push(time_n_separate()?);
        icb_ms.push(time_icb()?);
    }
    stats(&format!("separate x{n}"), separate.clone());
    stats(&format!("icb x{n}"), icb_ms.clone());
    let p50 = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let s = p50(separate);
    let i = p50(icb_ms);
    println!(
        "  ratio separate/icb={:.2}  saved≈{:.3} ms  per-cmd floor≈{:.3} us",
        s / i.max(1e-9),
        s - i,
        (s / n as f64) * 1000.0
    );
    println!(
        "  predict world: commands_saved × {:.1} us  (use run-348 ceiling from reports/fewer-compute-commands.md)",
        (s / n as f64) * 1000.0
    );
    Ok(())
}

fn noop_pso_icb(dev: &Dev) -> Result<Pso, String> {
    let l = dev
        .newLibraryWithSource_options_error(&NSString::from_str(NOOP_MSL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let f = l
        .newFunctionWithName(&NSString::from_str("noop"))
        .ok_or_else(|| "noop missing".to_string())?;
    let d = MTLComputePipelineDescriptor::new();
    d.setComputeFunction(Some(&f));
    d.setSupportIndirectCommandBuffers(true);
    dev.newComputePipelineStateWithDescriptor_options_reflection_error(
        &d,
        MTLPipelineOption::None,
        None,
    )
    .map_err(|e| e.localizedDescription().to_string())
}

pub fn run(args: &[String]) {
    let mut paths = Vec::new();
    let mut groups: Vec<[usize; 3]> = vec![
        [1, 1, 1],
        [5, 5, 33],
        [32, 32, 1],
        [128, 128, 1],
        [256, 256, 1],
    ];
    let mut tpg = None;
    let mut iters = 16usize;
    let mut uav_tex = None;
    let mut cbv_fill = CbvFill::Zero;
    let mut buf_fill = BufFill::Zero;
    let mut timeout_ms = None;
    let mut serial_n = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--groups" => {
                i += 1;
                let Some(list) = args.get(i) else {
                    eprintln!("--groups needs WxHxD[,WxHxD...]");
                    std::process::exit(2);
                };
                groups = list
                    .split(',')
                    .map(|s| parse_dim3(s).unwrap_or_else(|| {
                        eprintln!("bad groups {s}");
                        std::process::exit(2);
                    }))
                    .collect();
            }
            "--tpg" => {
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("--tpg needs XxYxZ");
                    std::process::exit(2);
                };
                tpg = Some(parse_dim3(s).unwrap_or_else(|| {
                    eprintln!("bad tpg {s}");
                    std::process::exit(2);
                }));
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!("--iters needs N");
                        std::process::exit(2);
                    });
            }
            "--uav-tex" => {
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("--uav-tex needs WxH or auto");
                    std::process::exit(2);
                };
                if s.eq_ignore_ascii_case("auto") {
                    uav_tex = Some(UavTexMode::Auto);
                } else {
                    let parts: Vec<_> = s.split(['x', 'X']).filter(|p| !p.is_empty()).collect();
                    if parts.len() != 2 {
                        eprintln!("--uav-tex needs WxH or auto");
                        std::process::exit(2);
                    }
                    let w: usize = parts[0].parse().unwrap_or(0);
                    let h: usize = parts[1].parse().unwrap_or(0);
                    if w == 0 || h == 0 {
                        eprintln!("--uav-tex needs nonzero WxH");
                        std::process::exit(2);
                    }
                    uav_tex = Some(UavTexMode::Fixed([w, h]));
                }
            }
            "--cbv-fill" => {
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("--cbv-fill needs zero|inc|u32:N|words:hex,…");
                    std::process::exit(2);
                };
                cbv_fill = CbvFill::parse(s).unwrap_or_else(|| {
                    eprintln!("--cbv-fill needs zero|inc|u32:N|words:hex,… (got {s})");
                    std::process::exit(2);
                });
            }
            "--buf-fill" => {
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("--buf-fill needs zero|u32:N");
                    std::process::exit(2);
                };
                buf_fill = BufFill::parse(s).unwrap_or_else(|| {
                    eprintln!("--buf-fill needs zero|u32:N (got {s})");
                    std::process::exit(2);
                });
            }
            "--timeout-ms" => {
                i += 1;
                timeout_ms = Some(args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--timeout-ms needs N");
                    std::process::exit(2);
                }));
            }
            "--serial" => {
                // `--serial N` or `--serial N,barrier`: N no-op dispatches in one encoder.
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("--serial needs N or N,barrier");
                    std::process::exit(2);
                };
                let mut parts = s.split(',');
                let n: usize = parts.next().and_then(|p| p.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--serial needs N or N,barrier");
                    std::process::exit(2);
                });
                let barrier = parts
                    .next()
                    .is_some_and(|p| p.eq_ignore_ascii_case("barrier"));
                serial_n = Some((n.max(1), barrier));
            }
            s if s.starts_with('-') => {
                eprintln!("unknown flag {s}");
                std::process::exit(2);
            }
            s => paths.push(Path::new(s).to_path_buf()),
        }
        i += 1;
    }
    if paths.is_empty() {
        eprintln!(
            "usage: victory-metal --cost <container> [--groups WxHxD[,...]] [--tpg XxYxZ] [--uav-tex WxH|auto] [--cbv-fill zero|inc|u32:N|words:hex,…] [--buf-fill zero|u32:N] [--timeout-ms N] [--serial N[,barrier]] [--iters N]"
        );
        std::process::exit(2);
    }
    for p in &paths {
        if let Err(e) = probe_one(
            p,
            &groups,
            tpg,
            iters,
            uav_tex,
            cbv_fill.clone(),
            buf_fill,
            timeout_ms,
            serial_n,
        ) {
            println!("hash={}: FAILED {e}", hash_prefix(p));
        }
        println!();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::native::{ResourceType, RootType, UsedResource};

    fn used(
        kind: ResourceType,
        slot: u8,
        lb: u32,
        dwords: u8,
        root: RootType,
    ) -> UsedResource {
        UsedResource {
            kind,
            root,
            table_offset_dwords: 0,
            lower_bound: lb,
            stride: 0,
            dwords,
            user_data: 0,
            slot,
        }
    }

    #[test]
    fn tex_extent_covers_2d_tpg_and_1d_tiled_groups() {
        assert_eq!(tex_extent_for([240, 135, 1], [8, 8, 1]), [1920, 1080]);
        // √256 = 16 → 120×16 by 68×16 = 1920×1088 (1080p-class; 68 does not divide 1080).
        assert_eq!(tex_extent_for([120, 68, 1], [256, 1, 1]), [1920, 1088]);
        assert_eq!(tex_extent_for([60, 34, 1], [256, 1, 1]), [960, 544]);
        assert_eq!(tex_extent_for([15, 270, 1], [32, 1, 1]), [1, 1]); // buffer-shaped
    }

    #[test]
    fn buf_bytes_scales_with_threads_and_floors_at_64kib() {
        assert_eq!(buf_bytes_for(1), 64 * 1024);
        assert_eq!(buf_bytes_for(4096), 4096 * 16);
    }

    #[test]
    fn traffic_expands_single_used_row_to_table_width() {
        let u = [used(
            ResourceType::Uav,
            0,
            11,
            4,
            RootType::Table,
        )];
        let tables = [(0u8, 12u32)];
        let tr = traffic_for(&u, &tables, 1, [15, 270, 1], [32, 1, 1], None);
        assert_eq!(tr.n_buf_uav, 12);
        assert_eq!(tr.n_cbv, 1);
        assert_eq!(tr.n_tex_uav, 0);
        let threads = 15 * 270 * 32;
        assert_eq!(tr.buf_bytes, buf_bytes_for(threads));
        assert_eq!(tr.bytes_written, 12 * tr.buf_bytes);
    }

    #[test]
    fn traffic_counts_mixed_texture_used_rows_without_over_expand() {
        let u = [
            used(ResourceType::Uav, 0, 0, 8, RootType::Table),
            used(ResourceType::Uav, 0, 1, 8, RootType::Table),
            used(ResourceType::Uav, 0, 2, 4, RootType::Table),
            used(ResourceType::Srv, 1, 0, 8, RootType::Table),
        ];
        let tables = [(0u8, 3u32), (1u8, 1u32)];
        let tr = traffic_for(&u, &tables, 1, [20, 12, 1], [256, 1, 1], None);
        assert_eq!(tr.tex_w, 320);
        assert_eq!(tr.tex_h, 192);
        assert_eq!(tr.n_tex_uav, 2);
        assert_eq!(tr.n_buf_uav, 1);
        assert_eq!(tr.n_tex_srv, 1);
    }

    #[test]
    fn cbv_fill_parses_and_writes_dword_patterns() {
        assert_eq!(CbvFill::parse("zero"), Some(CbvFill::Zero));
        assert_eq!(CbvFill::parse("inc"), Some(CbvFill::Inc));
        assert_eq!(CbvFill::parse("u32:7"), Some(CbvFill::Dword(7)));
        assert_eq!(CbvFill::parse("16"), Some(CbvFill::Dword(16)));
        assert_eq!(CbvFill::parse("nope"), None);
        assert_eq!(
            CbvFill::parse("words:3c0,21c,0"),
            Some(CbvFill::Words(vec![0x3c0, 0x21c, 0]))
        );
        assert_eq!(BufFill::parse("u32:1"), Some(BufFill::Dword(1)));
        assert_eq!(BufFill::parse("zero"), Some(BufFill::Zero));

        let mut buf = [0u8; 16];
        CbvFill::Dword(0x0102_0304).apply(&mut buf);
        assert_eq!(&buf[..4], &0x0102_0304u32.to_le_bytes());
        assert_eq!(&buf[4..8], &0x0102_0304u32.to_le_bytes());

        let mut inc = [0u8; 12];
        CbvFill::Inc.apply(&mut inc);
        assert_eq!(&inc[..4], &0u32.to_le_bytes());
        assert_eq!(&inc[4..8], &1u32.to_le_bytes());
        assert_eq!(&inc[8..12], &2u32.to_le_bytes());

        let mut words = [0u8; 12];
        CbvFill::Words(vec![0xf0, 0x87]).apply(&mut words);
        assert_eq!(&words[..4], &0xf0u32.to_le_bytes());
        assert_eq!(&words[4..8], &0x87u32.to_le_bytes());
        assert_eq!(&words[8..12], &0u32.to_le_bytes());
    }
}
