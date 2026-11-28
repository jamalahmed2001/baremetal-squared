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
use victory_shader::native::{HwStage, StageIo};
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

fn time_dispatch(
    q: &Queue,
    pso: &Pso,
    groups: [usize; 3],
    tpg: [usize; 3],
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
    cb.waitUntilCompleted();
    if let Some(err) = cb.error() {
        return Err(err.localizedDescription().to_string());
    }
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
    uav_tex: Option<[usize; 2]>,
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

    // Scratch: large shared buffer for root views + noop counter. Counts only; contents ignored.
    let scratch_bytes = 64 * 1024 * 1024usize;
    let scratch = dev
        .newBufferWithLength_options(scratch_bytes, MTLResourceOptions::StorageModeShared)
        .ok_or("scratch alloc")?;
    let gpu = scratch.gpuAddress();

    // Optional real-sized texture UAV/SRV traffic (`--uav-tex WxH`).
    let (uav_tex_obj, heap_buf) = if let Some([w, h]) = uav_tex {
        let td = MTLTextureDescriptor::new();
        td.setPixelFormat(MTLPixelFormat::RGBA16Float);
        td.setTextureType(MTLTextureType::Type2D);
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        // SAFETY: nonzero dimensions from the caller.
        unsafe {
            td.setWidth(w);
            td.setHeight(h);
        }
        let tex = dev
            .newTextureWithDescriptor(&td)
            .ok_or("uav-tex alloc")?;
        let tex_id = {
            let id = tex.gpuResourceID();
            // MTLResourceID is a 64-bit handle on Apple Silicon.
            unsafe { std::mem::transmute::<_, u64>(id) }
        };
        let max_lb = native
            .used
            .iter()
            .map(|u| u.lower_bound as usize)
            .max()
            .unwrap_or(0);
        let heap_len = (max_lb + 1).max(1) * ENTRY;
        let heap = dev
            .newBufferWithLength_options(heap_len, MTLResourceOptions::StorageModeShared)
            .ok_or("uav-tex heap alloc")?;
        // SAFETY: shared heap; each entry is three u64 words.
        unsafe {
            let base = heap.contents().as_ptr().cast::<u64>();
            for u in &native.used {
                let i = u.lower_bound as usize;
                let p = base.add(i * ENTRY / 8);
                if u.dwords >= 8 {
                    // IRDescriptorTableSetTexture: {0, textureViewID, minLOD}.
                    *p = 0;
                    *p.add(1) = tex_id;
                    *p.add(2) = 0;
                } else {
                    // Buffer-shaped entry → a scratch slice.
                    let addr = gpu + ((i * 65536) % (scratch_bytes.saturating_sub(65536))) as u64;
                    *p = addr;
                    *p.add(1) = 0;
                    *p.add(2) = 65536;
                }
            }
        }
        println!("  uav_tex={}x{} heap_entries≈{}", w, h, max_lb + 1);
        (Some(tex), Some(heap))
    } else {
        (None, None)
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
    for i in 0..view_count {
        while !ab.len().is_multiple_of(8) {
            ab.push(0);
        }
        // Distinct 64 KiB slices so bounds-checked views do not all alias one page.
        let addr = gpu + ((i * 65536) % (scratch_bytes.saturating_sub(65536))) as u64;
        ab.extend(addr.to_le_bytes());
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
    };

    // Warmup once per shape so first-compile noise is out of the timings.
    for &groups in group_shapes {
        let _ = time_dispatch(&q, &pso, groups, tpg, bind_real);
        let _ = time_dispatch(&q, &nop, groups, tpg, |e| {
            // SAFETY: scratch lives for the dispatch.
            unsafe { e.setBuffer_offset_atIndex(Some(&scratch), 0, 0) };
        });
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
            match time_dispatch(&q, &pso, groups, tpg, bind_real) {
                Ok(ms) => real.push(ms),
                Err(e) => {
                    real_err = Some(e);
                    break;
                }
            }
        }
        for _ in 0..iters {
            noop.push(time_dispatch(&q, &nop, groups, tpg, |e| {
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
        let gs = vec![groups; n];
        victory_metal::icb::encode_direct_dispatches(
            &icb,
            &gs,
            tpg,
            Some((ProtocolObject::from_ref(&*scratch), 0)),
        );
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
                    eprintln!("--uav-tex needs WxH");
                    std::process::exit(2);
                };
                let parts: Vec<_> = s.split(['x', 'X']).filter(|p| !p.is_empty()).collect();
                if parts.len() != 2 {
                    eprintln!("--uav-tex needs WxH");
                    std::process::exit(2);
                }
                let w: usize = parts[0].parse().unwrap_or(0);
                let h: usize = parts[1].parse().unwrap_or(0);
                if w == 0 || h == 0 {
                    eprintln!("--uav-tex needs nonzero WxH");
                    std::process::exit(2);
                }
                uav_tex = Some([w, h]);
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
            "usage: victory-metal --cost <container> [--groups WxHxD[,...]] [--tpg XxYxZ] [--uav-tex WxH] [--iters N]"
        );
        std::process::exit(2);
    }
    for p in &paths {
        if let Err(e) = probe_one(p, &groups, tpg, iters, uav_tex) {
            println!("hash={}: FAILED {e}", hash_prefix(p));
        }
        println!();
    }
}
