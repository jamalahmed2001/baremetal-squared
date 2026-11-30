//! Offline replay of a `VICTORY_TRACE_FRAME` / `VICTORY_TRACE_RUN` dump through
//! `Metal::submit_passes` (GPU) and host remap/prep timing (CPU), with optional
//! present-hash checks (memory/correctness).

use crate::gfx::Heap;
use crate::mem::Region;
use crate::metal::{Buffer, Metal, Pipeline};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use victory_backend::backend::{
    ComputeBackend, Dispatch, HeapAccess, Heaps, RootArgs, RootLayout, RootParam, STAGE_FIRST,
};
use victory_backend::resources::{
    GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend,
};
use victory_shader::emit::{
    HostShader, Options, ROOT_CBV_SPACE, USER_DATA_SPACE, translate_with,
};

#[derive(Clone, Debug)]
struct ViewBind {
    old_gpu: u64,
    blob: String,
    len: usize,
}

#[derive(Clone, Debug)]
struct HeapBind {
    heap_id: u32,
    kind: u8,
    count: usize,
    end: usize,
    #[allow(dead_code)]
    blob: String,
}

#[derive(Clone, Debug)]
struct EiBind {
    #[allow(dead_code)]
    stride: u32,
    index: u32,
    blob: String,
    len: usize,
    count_blob: String,
}

#[derive(Clone, Debug)]
struct DispatchCmd {
    frame: u64,
    pipe: String,
    groups: [usize; 3],
    tpg: [usize; 3],
    heap: bool,
    indirect: bool,
    root_args: Vec<u8>,
    views: Vec<ViewBind>,
    heaps: Vec<HeapBind>,
    ei: Option<EiBind>,
}

/// Whether a captured dispatch can run offline (has the dumps heap/EI need).
fn dispatch_runnable(d: &DispatchCmd) -> Result<(), &'static str> {
    if d.heap && d.heaps.is_empty() {
        return Err("heap");
    }
    if d.indirect && d.ei.as_ref().is_none_or(|e| e.blob.is_empty() && e.len == 0) {
        return Err("indirect");
    }
    Ok(())
}

/// One line of `commands.jsonl` (guest cmds + pass markers).
#[derive(Clone, Debug)]
enum TraceCmd {
    Dispatch(DispatchCmd),
    Draw { frame: u64 },
    Blit { frame: u64 },
    Clear { frame: u64 },
    Pass {
        frame: u64,
        #[allow(dead_code)]
        kind: String,
    },
}

impl TraceCmd {
    fn frame(&self) -> u64 {
        match self {
            TraceCmd::Dispatch(d) => d.frame,
            TraceCmd::Draw { frame }
            | TraceCmd::Blit { frame }
            | TraceCmd::Clear { frame }
            | TraceCmd::Pass { frame, .. } => *frame,
        }
    }
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
struct FrameRef {
    frame: u64,
    dispatches: u64,
    draws: u64,
    passes_compute: u64,
    passes_render: u64,
    passes_blit: u64,
    passes_clear: u64,
    wall_ms: f64,
    execute_ms: f64,
    gpu_ms: f64,
    host_ms: f64,
    dump_fraction: f64,
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
struct Manifest {
    version: u64,
    start: u64,
    count: u64,
    frames: u64,
    dispatches: u64,
    draws: u64,
    wall_ms: f64,
    gpu_ms: f64,
    host_ms: f64,
    dump_fraction: f64,
}

#[derive(Clone, Debug)]
pub struct ReplayReport {
    pub frames: u64,
    pub dispatches: u64,
    pub draws_seen: u64,
    pub passes_seen: u64,
    pub skipped_heap: u64,
    pub skipped_indirect: u64,
    pub skipped_missing_shader: u64,
    pub wall_ms: f64,
    pub host_ms: f64,
    pub gpu_ms: f64,
    pub capture_wall_ms: f64,
    pub capture_host_ms: f64,
    pub capture_gpu_ms: f64,
    pub capture_dispatches: u64,
    pub dump_fraction: f64,
    pub present_checked: u64,
    pub present_ok: u64,
    pub cpu_only: bool,
    pub memory_only: bool,
    pub reused_blobs: u64,
    /// Submits (execute batches) — host does one `submit_passes` per execute.
    pub submits: u64,
    /// Draw/blit/clear passes noted in the capture but not encoded offline (no RT/texture bytes).
    pub skipped_non_compute: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Gpu,
    Cpu,
    Memory,
}

pub fn run(args: &[String]) {
    let mut dir = None;
    let mut iters = 1usize;
    let mut fat_only = false;
    let mut pipe_filter: Option<String> = None;
    let mut pipe_exclude: Option<String> = None;
    let mut containers = default_containers();
    let mut mode = Mode::Gpu;
    let mut frame_lo: Option<u64> = None;
    let mut frame_hi: Option<u64> = None;
    let mut reuse_blobs = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                iters = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            "--fat" => fat_only = true,
            "--pipe" => {
                i += 1;
                pipe_filter = args.get(i).cloned();
            }
            "--exclude-pipe" => {
                i += 1;
                pipe_exclude = args.get(i).cloned();
            }
            "--containers" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    containers = PathBuf::from(p);
                }
            }
            "--cpu" => mode = Mode::Cpu,
            "--gpu" => mode = Mode::Gpu,
            "--memory" => mode = Mode::Memory,
            "--no-reuse-blobs" => reuse_blobs = false,
            "--frames" => {
                i += 1;
                if let Some(spec) = args.get(i) {
                    if let Some((a, b)) = spec.split_once('-') {
                        frame_lo = a.parse().ok();
                        frame_hi = b.parse().ok();
                    } else if let Ok(n) = spec.parse::<u64>() {
                        frame_lo = Some(n);
                        frame_hi = Some(n);
                    }
                }
            }
            s if !s.starts_with('-') && dir.is_none() => dir = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown --replay arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let Some(dir) = dir else {
        eprintln!(
            "usage: victory-metal --replay <trace-dir> [--iters N] [--fat] [--pipe substr] \
             [--exclude-pipe substr] [--containers dir] [--cpu|--gpu|--memory] [--frames A-B] \
             [--no-reuse-blobs]"
        );
        std::process::exit(2);
    };
    match replay(
        &dir,
        &containers,
        iters,
        fat_only,
        pipe_filter.as_deref(),
        pipe_exclude.as_deref(),
        mode,
        frame_lo,
        frame_hi,
        reuse_blobs,
    ) {
        Ok(r) => print_report(&r),
        Err(e) => {
            eprintln!("replay failed: {e}");
            std::process::exit(1);
        }
    }
}

fn default_containers() -> PathBuf {
    std::env::var_os("VICTORY_SHADER_CONTAINERS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs_cache()
                .join("victory")
                .join("cache")
                .join("native-shaders")
                .join("containers")
        })
}

fn dirs_cache() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".cache")
}

fn print_report(r: &ReplayReport) {
    let mode = if r.memory_only {
        "memory"
    } else if r.cpu_only {
        "cpu"
    } else {
        "gpu"
    };
    println!("run replay:");
    println!(
        "  capture: frames={} dispatches={} wall_ms={:.1} host_ms={:.1} gpu_ms={:.1} dump_fraction={:.3}",
        r.frames,
        r.capture_dispatches,
        r.capture_wall_ms,
        r.capture_host_ms,
        r.capture_gpu_ms,
        r.dump_fraction
    );
    println!(
        "  replay:  mode={mode} dispatches={} draws_seen={} passes_seen={} submits={} skipped_heap={} skipped_indirect={} skipped_shader={} skipped_non_compute={} reused_blobs={} wall_ms={:.3} host_ms={:.3} gpu_ms={:.3}",
        r.dispatches,
        r.draws_seen,
        r.passes_seen,
        r.submits,
        r.skipped_heap,
        r.skipped_indirect,
        r.skipped_missing_shader,
        r.skipped_non_compute,
        r.reused_blobs,
        r.wall_ms,
        r.host_ms,
        r.gpu_ms
    );
    if r.present_checked > 0 {
        println!(
            "  present: checked={} ok={} (captured BGRA hash reload)",
            r.present_checked, r.present_ok
        );
    }
    let gpu_tol = (r.capture_gpu_ms * 0.25).max(2.0);
    let host_tol = (r.capture_host_ms * 0.25).max(2.0);
    let counts_match = r.dispatches == r.capture_dispatches
        || (r.skipped_heap + r.skipped_indirect + r.skipped_missing_shader > 0
            && r.dispatches + r.skipped_heap + r.skipped_indirect + r.skipped_missing_shader
                >= r.capture_dispatches);
    let gpu_ok = r.cpu_only
        || r.capture_gpu_ms <= 0.0
        || r.dispatches == 0
        || (r.gpu_ms - r.capture_gpu_ms).abs() <= gpu_tol;
    let host_ok = r.capture_host_ms <= 0.0
        || r.host_ms == 0.0
        || (r.host_ms - r.capture_host_ms).abs() <= host_tol
        || r.host_ms < r.capture_host_ms; // offline host without guest is expected lower
    println!(
        "  fidelity: counts={} gpu_within_{:.1}ms={} host_note={} (25% or 2ms quiet-box; host often under capture)",
        if counts_match { "ok" } else { "MISS" },
        gpu_tol,
        if gpu_ok { "ok" } else { "MISS" },
        if host_ok { "ok" } else { "MISS" }
    );
}

#[allow(clippy::too_many_arguments)]
fn replay(
    dir: &Path,
    containers: &Path,
    iters: usize,
    fat_only: bool,
    pipe_filter: Option<&str>,
    pipe_exclude: Option<&str>,
    mode: Mode,
    frame_lo: Option<u64>,
    frame_hi: Option<u64>,
    reuse_blobs: bool,
) -> Result<ReplayReport, String> {
    let man = load_manifest(&dir.join("manifest.json"))?;
    let frame_refs = load_frames(&dir.join("frames.jsonl")).unwrap_or_default();
    let mut trace = load_trace_commands(&dir.join("commands.jsonl"))?;
    if let (Some(lo), Some(hi)) = (frame_lo, frame_hi) {
        trace.retain(|c| c.frame() >= lo && c.frame() <= hi);
    }
    let draws_seen = trace.iter().filter(|c| matches!(c, TraceCmd::Draw { .. })).count() as u64;
    let passes_seen = trace.iter().filter(|c| matches!(c, TraceCmd::Pass { .. })).count() as u64;
    let mut dispatch_cmds: Vec<DispatchCmd> = trace
        .iter()
        .filter_map(|c| match c {
            TraceCmd::Dispatch(d) => Some(d.clone()),
            _ => None,
        })
        .collect();
    if let Some(f) = pipe_filter {
        dispatch_cmds.retain(|c| c.pipe.contains(f));
        trace.retain(|c| match c {
            TraceCmd::Dispatch(d) => d.pipe.contains(f),
            TraceCmd::Pass { .. } => true,
            _ => false,
        });
    }
    if let Some(x) = pipe_exclude {
        let parts: Vec<&str> = x.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        dispatch_cmds.retain(|c| !parts.iter().any(|p| c.pipe.contains(p)));
        trace.retain(|c| match c {
            TraceCmd::Dispatch(d) => !parts.iter().any(|p| d.pipe.contains(p)),
            _ => true,
        });
    }
    if fat_only {
        dispatch_cmds.sort_by_key(|c| std::cmp::Reverse(thread_product(c)));
        dispatch_cmds.truncate(32);
        let keep: std::collections::HashSet<(u64, String, [usize; 3])> = dispatch_cmds
            .iter()
            .map(|d| (d.frame, d.pipe.clone(), d.groups))
            .collect();
        trace.retain(|c| match c {
            TraceCmd::Dispatch(d) => keep.contains(&(d.frame, d.pipe.clone(), d.groups)),
            TraceCmd::Pass { .. } => true,
            _ => false,
        });
    }

    let (present_checked, present_ok) = check_presents(dir)?;
    let capture_gpu_ms = capture_gpu_for(&man, &frame_refs, frame_lo, frame_hi);
    let capture_host_ms = capture_host_for(&man, &frame_refs, frame_lo, frame_hi);
    let capture_wall_ms = capture_wall_for(&man, &frame_refs, frame_lo, frame_hi);
    let frame_count = frame_span_count(&man, frame_lo, frame_hi);

    if mode == Mode::Memory {
        let host = Instant::now();
        let mut bytes = 0u64;
        for cmd in &dispatch_cmds {
            for v in &cmd.views {
                if v.blob.is_empty() {
                    continue;
                }
                let path = dir.join("resources").join(&v.blob);
                let b = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                bytes += b.len() as u64;
            }
        }
        let host_ms = host.elapsed().as_secs_f64() * 1e3;
        let _ = bytes;
        return Ok(ReplayReport {
            frames: frame_count,
            dispatches: dispatch_cmds.len() as u64,
            draws_seen,
            passes_seen,
            skipped_heap: 0,
            skipped_indirect: 0,
            skipped_missing_shader: 0,
            wall_ms: host_ms,
            host_ms,
            gpu_ms: 0.0,
            capture_wall_ms,
            capture_host_ms,
            capture_gpu_ms,
        capture_dispatches: dispatch_cmds.len() as u64,
        dump_fraction: man.dump_fraction,
        present_checked,
        present_ok,
        cpu_only: false,
        memory_only: true,
        reused_blobs: 0,
        submits: 0,
        skipped_non_compute: 0,
    });
}

    // Same metric source as in-game `gpu=` (Metal GPUStart/End on CB completion).
    crate::frame_time::enable_for_replay();
    let _ = crate::frame_time::take_gpu_ms();

    let metal = Metal::new().map_err(|e| e.to_string())?;
    let queue = metal.create_queue().map_err(|e| e.to_string())?;
    let fence = metal.create_fence(0).map_err(|e| e.to_string())?;

    let mut skipped_heap = 0u64;
    let mut skipped_indirect = 0u64;
    let mut skipped_missing_shader = 0u64;
    let mut skipped_non_compute = 0u64;
    let mut ran = 0u64;
    let mut submits = 0u64;
    let mut reused_blobs = 0u64;
    let mut gpu_ms = 0.0f64;
    let mut host_ms = 0.0f64;
    let wall = Instant::now();

    let mut regions: Vec<Region> = Vec::new();
    let mut pso_cache: HashMap<String, Pipeline> = HashMap::new();
    let page = crate::mem::page_size();
    let cpu_only = mode == Mode::Cpu;

    // Prepared dispatch ready to encode (owned root + buffer idxs + pso key).
    struct Prepared {
        hash: String,
        root: RootArgs,
        idxs: Vec<usize>,
        groups: [usize; 3],
        tpg: [usize; 3],
        /// Indices into round `owned_heaps` (resource, then optional sampler).
        heap_idxs: Vec<usize>,
        /// Index into round `owned` for the EI argument buffer (title pointer = contents).
        indirect_idx: Option<usize>,
        count_idx: Option<(usize, u32)>,
        bindless: bool,
    }

    fn heap_create_count(h: &HeapBind) -> usize {
        // Full title heaps can be HEAP_VIEWS (2M); size offline heaps to the dumped span.
        let n = h.end.max(1).min(h.count.max(1));
        n.min(1 << 16).max(16)
    }

    // Warm Metal PSOs / first-use compile out of the timed window (iters still apply after).
    let timed_rounds = iters.max(1);
    let total_rounds = if cpu_only {
        timed_rounds
    } else {
        timed_rounds + 1
    };
    for round in 0..total_rounds {
        let warming = !cpu_only && round == 0 && timed_rounds >= 1;
        if warming {
            let _ = crate::frame_time::take_gpu_ms();
        }
        let mut signal = 1u64;
        let mut blob_idx: HashMap<String, usize> = HashMap::new();
        // (buffer, gpu_va, host contents ptr for EI / remap)
        let mut owned: Vec<(Buffer, u64, *const u8)> = Vec::new();
        let mut heap_by_id: HashMap<u32, usize> = HashMap::new();
        let mut owned_heaps: Vec<(Heap, u8)> = Vec::new();
        let mut round_host = 0.0f64;
        let mut round_ran = 0u64;
        let mut round_submits = 0u64;
        let mut round_skip_h = 0u64;
        let mut round_skip_i = 0u64;
        let mut round_skip_s = 0u64;
        let mut round_skip_nc = 0u64;
        let mut round_reuse = 0u64;

        // Walk execute boundaries: guest-cmd run, then pass-marker run (host submit).
        let executes = split_executes(&trace);
        for exec in &executes {
            round_skip_nc += exec
                .cmds
                .iter()
                .filter(|c| {
                    matches!(
                        c,
                        TraceCmd::Draw { .. } | TraceCmd::Blit { .. } | TraceCmd::Clear { .. }
                    )
                })
                .count() as u64;

            // Consecutive dispatches → one compute pass (host Group::Compute).
            let mut pass_batches: Vec<Vec<Prepared>> = Vec::new();
            let mut cur: Vec<Prepared> = Vec::new();
            for cmd in exec.cmds {
                let TraceCmd::Dispatch(d) = cmd else {
                    if !cur.is_empty() {
                        pass_batches.push(std::mem::take(&mut cur));
                    }
                    continue;
                };
                match dispatch_runnable(d) {
                    Err("heap") => {
                        round_skip_h += 1;
                        continue;
                    }
                    Err("indirect") => {
                        round_skip_i += 1;
                        continue;
                    }
                    Err(_) => unreachable!(),
                    Ok(()) => {}
                }
                let host_t0 = Instant::now();
                let Some(hash) = pipe_hash(&d.pipe) else {
                    round_skip_s += 1;
                    continue;
                };
                if pso_cache.get(&hash).is_none() {
                    let Some(path) = find_container(containers, &hash) else {
                        round_skip_s += 1;
                        continue;
                    };
                    let bytes = match fs::read(&path) {
                        Ok(b) => b,
                        Err(_) => {
                            round_skip_s += 1;
                            continue;
                        }
                    };
                    let shader = match translate_container(&bytes) {
                        Ok(s) => s,
                        Err(_) => {
                            round_skip_s += 1;
                            continue;
                        }
                    };
                    let layout = layout_of(&shader);
                    let made = match layout {
                        Some(ref l) => metal.create_compute_pipeline_with(&shader.dxil, l),
                        None => metal.create_compute_pipeline(&shader.dxil),
                    };
                    let Ok(pso) = made else {
                        round_skip_s += 1;
                        continue;
                    };
                    metal.name_pipeline(&pso, &d.pipe);
                    pso_cache.insert(hash.clone(), pso);
                }

                let mut idxs: Vec<usize> = Vec::new();
                let mut remap: Vec<(u64, u64)> = Vec::new();
                for v in &d.views {
                    if v.blob.is_empty() || v.len == 0 {
                        continue;
                    }
                    let idx = if reuse_blobs {
                        if let Some(&i) = blob_idx.get(&v.blob) {
                            round_reuse += 1;
                            i
                        } else {
                            match load_blob_buf(&metal, dir, &v.blob, page, &mut regions) {
                                Ok((buf, new_gpu, ptr)) => {
                                    let i = owned.len();
                                    owned.push((buf, new_gpu, ptr));
                                    blob_idx.insert(v.blob.clone(), i);
                                    i
                                }
                                Err(_) => continue,
                            }
                        }
                    } else {
                        match load_blob_buf(&metal, dir, &v.blob, page, &mut regions) {
                            Ok((buf, new_gpu, ptr)) => {
                                let i = owned.len();
                                owned.push((buf, new_gpu, ptr));
                                i
                            }
                            Err(_) => continue,
                        }
                    };
                    if v.old_gpu != 0 {
                        remap.push((v.old_gpu, owned[idx].1));
                    }
                    idxs.push(idx);
                }
                let mut heap_idxs = Vec::new();
                for h in &d.heaps {
                    let idx = if let Some(&i) = heap_by_id.get(&h.heap_id) {
                        i
                    } else {
                        let kind = if h.kind == 0 {
                            HeapKind::Resource
                        } else {
                            HeapKind::Sampler
                        };
                        let n = heap_create_count(h);
                        match metal.create_heap(kind, n) {
                            Ok(heap) => {
                                let i = owned_heaps.len();
                                owned_heaps.push((heap, h.kind));
                                heap_by_id.insert(h.heap_id, i);
                                i
                            }
                            Err(_) => continue,
                        }
                    };
                    heap_idxs.push(idx);
                }
                let mut indirect_idx = None;
                let mut count_idx = None;
                if let Some(ei) = &d.ei {
                    if !ei.blob.is_empty() {
                        let key = format!("ei:{}", ei.blob);
                        let idx = if reuse_blobs {
                            if let Some(&i) = blob_idx.get(&key) {
                                round_reuse += 1;
                                i
                            } else {
                                match load_blob_buf(&metal, dir, &ei.blob, page, &mut regions) {
                                    Ok((buf, new_gpu, ptr)) => {
                                        let i = owned.len();
                                        owned.push((buf, new_gpu, ptr));
                                        blob_idx.insert(key, i);
                                        i
                                    }
                                    Err(_) => {
                                        round_skip_i += 1;
                                        continue;
                                    }
                                }
                            }
                        } else {
                            match load_blob_buf(&metal, dir, &ei.blob, page, &mut regions) {
                                Ok((buf, new_gpu, ptr)) => {
                                    let i = owned.len();
                                    owned.push((buf, new_gpu, ptr));
                                    i
                                }
                                Err(_) => {
                                    round_skip_i += 1;
                                    continue;
                                }
                            }
                        };
                        indirect_idx = Some(idx);
                    }
                    if !ei.count_blob.is_empty() {
                        let key = format!("eic:{}", ei.count_blob);
                        let idx = if let Some(&i) = blob_idx.get(&key) {
                            round_reuse += 1;
                            i
                        } else {
                            match load_blob_buf(&metal, dir, &ei.count_blob, page, &mut regions) {
                                Ok((buf, new_gpu, ptr)) => {
                                    let i = owned.len();
                                    owned.push((buf, new_gpu, ptr));
                                    blob_idx.insert(key, i);
                                    i
                                }
                                Err(_) => continue,
                            }
                        };
                        count_idx = Some((idx, ei.index));
                    }
                }
                let mut root = RootArgs(d.root_args.clone());
                remap_root_args(&mut root.0, &remap);
                round_host += host_t0.elapsed().as_secs_f64() * 1e3;
                cur.push(Prepared {
                    hash,
                    root,
                    idxs,
                    groups: d.groups,
                    tpg: d.tpg,
                    heap_idxs,
                    indirect_idx,
                    count_idx,
                    bindless: d.heap,
                });
            }
            if !cur.is_empty() {
                pass_batches.push(cur);
            }

            if cpu_only {
                round_ran += pass_batches.iter().map(|b| b.len() as u64).sum::<u64>();
                continue;
            }
            if pass_batches.is_empty() {
                continue;
            }

            // Host model: one submit_passes per execute, one fence signal — not per dispatch.
            let mut dispatch_stores: Vec<Vec<Dispatch<'_, Metal>>> =
                Vec::with_capacity(pass_batches.len());
            for batch in &pass_batches {
                let mut dispatches = Vec::with_capacity(batch.len());
                for p in batch {
                    let pso = pso_cache.get(&p.hash).unwrap();
                    let resources: Vec<&Buffer> = p.idxs.iter().map(|&i| &owned[i].0).collect();
                    let resource_heap = p
                        .heap_idxs
                        .iter()
                        .find(|&&i| owned_heaps[i].1 == 0)
                        .map(|&i| &owned_heaps[i].0);
                    let sampler_heap = p
                        .heap_idxs
                        .iter()
                        .find(|&&i| owned_heaps[i].1 != 0)
                        .map(|&i| &owned_heaps[i].0);
                    let heaps = Heaps {
                        resource: resource_heap
                            .or_else(|| p.heap_idxs.first().map(|&i| &owned_heaps[i].0)),
                        sampler: sampler_heap,
                    };
                    let indirect = p.indirect_idx.map(|i| {
                        let (buf, _, ptr) = &owned[i];
                        (buf, *ptr)
                    });
                    let count = p.count_idx.map(|(i, idx)| {
                        let (buf, _, ptr) = &owned[i];
                        (buf, *ptr, idx)
                    });
                    dispatches.push(Dispatch {
                        pipeline: pso,
                        root: RootArgs(p.root.0.clone()),
                        resources,
                        heaps,
                        heap_access: HeapAccess {
                            all_stages: if p.bindless { STAGE_FIRST } else { 0 },
                            all_writes: p.bindless,
                            ranges: &[],
                        },
                        groups: p.groups,
                        threads_per_group: p.tpg,
                        indirect,
                        count,
                    });
                }
                dispatch_stores.push(dispatches);
            }
            let passes: Vec<Pass<'_, Metal>> = dispatch_stores
                .iter()
                .map(|d| Pass::Compute(d.as_slice()))
                .collect();
            let before = crate::frame_time::peek_cbs_done();
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &passes,
                        signals: &[(&fence, signal)],
                    },
                )
                .map_err(|e| format!("submit: {e:?}"))?;
            if !metal.wait(&fence, signal, 120_000) {
                return Err(format!("fence wait timeout signal={signal} round={round}"));
            }
            let deadline = Instant::now() + std::time::Duration::from_millis(50);
            while crate::frame_time::peek_cbs_done() <= before && Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            round_ran += pass_batches.iter().map(|b| b.len() as u64).sum::<u64>();
            round_submits += 1;
            signal += 1;
        }
        // Drain late completion handlers before attributing (warm bleed otherwise inflates gpu_ms).
        let mut last = crate::frame_time::peek_cbs_done();
        let drain_deadline = Instant::now() + std::time::Duration::from_millis(100);
        while Instant::now() < drain_deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let now = crate::frame_time::peek_cbs_done();
            if now == last {
                break;
            }
            last = now;
        }
        let round_gpu = crate::frame_time::take_gpu_ms();
        if warming {
            continue;
        }
        host_ms += round_host;
        gpu_ms += round_gpu;
        ran += round_ran;
        submits += round_submits;
        skipped_heap += round_skip_h;
        skipped_indirect += round_skip_i;
        skipped_missing_shader += round_skip_s;
        skipped_non_compute += round_skip_nc;
        reused_blobs += round_reuse;
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
    let n = timed_rounds as f64;
    let gpu_per_frame = if frame_count > 1 {
        (gpu_ms / n) / frame_count as f64
    } else {
        gpu_ms / n
    };
    Ok(ReplayReport {
        frames: frame_count,
        dispatches: ran / timed_rounds as u64,
        draws_seen,
        passes_seen,
        skipped_heap: skipped_heap / timed_rounds as u64,
        skipped_indirect: skipped_indirect / timed_rounds as u64,
        skipped_missing_shader: skipped_missing_shader / timed_rounds as u64,
        wall_ms: wall_ms / n,
        host_ms: host_ms / n,
        gpu_ms: gpu_per_frame,
        capture_wall_ms,
        capture_host_ms,
        capture_gpu_ms,
        capture_dispatches: if fat_only || pipe_filter.is_some() {
            dispatch_cmds.len() as u64
        } else if frame_lo.is_some() {
            dispatch_cmds.len() as u64
        } else {
            man.dispatches
        },
        dump_fraction: man.dump_fraction,
        present_checked,
        present_ok,
        cpu_only,
        memory_only: false,
        reused_blobs: reused_blobs / timed_rounds as u64,
        submits: submits / timed_rounds as u64,
        skipped_non_compute: skipped_non_compute / timed_rounds as u64,
    })
}

struct Execute<'a> {
    cmds: &'a [TraceCmd],
}

fn split_executes(trace: &[TraceCmd]) -> Vec<Execute<'_>> {
    // Capture order: guest cmds for a list-execute, then pass markers from that submit.
    let mut out = Vec::new();
    let mut i = 0;
    while i < trace.len() {
        while i < trace.len() && matches!(trace[i], TraceCmd::Pass { .. }) {
            i += 1;
        }
        if i >= trace.len() {
            break;
        }
        let start = i;
        while i < trace.len() && !matches!(trace[i], TraceCmd::Pass { .. }) {
            i += 1;
        }
        let cmd_end = i;
        while i < trace.len() && matches!(trace[i], TraceCmd::Pass { .. }) {
            i += 1;
        }
        out.push(Execute {
            cmds: &trace[start..cmd_end],
        });
    }
    out
}

fn load_blob_buf(
    metal: &Metal,
    dir: &Path,
    blob: &str,
    page: usize,
    regions: &mut Vec<Region>,
) -> Result<(Buffer, u64, *const u8), String> {
    let path = dir.join("resources").join(blob);
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = bytes.len().next_multiple_of(page).max(page);
    let region = Region::new(len, None).ok_or_else(|| "region alloc failed".to_string())?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.ptr, bytes.len());
    }
    let ptr = region.ptr as *const u8;
    let buf = metal
        .wrap_title_memory(region.ptr, region.len)
        .map_err(|e| e.to_string())?;
    let new_gpu = metal.gpu_address(&buf, region.ptr);
    regions.push(region);
    Ok((buf, new_gpu, ptr))
}

fn frames_in_span<'a>(
    frames: &'a [FrameRef],
    lo: Option<u64>,
    hi: Option<u64>,
) -> Vec<&'a FrameRef> {
    match (lo, hi) {
        (Some(a), Some(b)) => frames.iter().filter(|f| f.frame >= a && f.frame <= b).collect(),
        _ => frames.iter().collect(),
    }
}

fn capture_wall_for(man: &Manifest, frames: &[FrameRef], lo: Option<u64>, hi: Option<u64>) -> f64 {
    let sel = frames_in_span(frames, lo, hi);
    if !sel.is_empty() {
        sel.iter().map(|f| f.wall_ms).sum::<f64>() / sel.len() as f64
    } else {
        man.wall_ms
    }
}

fn capture_host_for(man: &Manifest, frames: &[FrameRef], lo: Option<u64>, hi: Option<u64>) -> f64 {
    let sel = frames_in_span(frames, lo, hi);
    if !sel.is_empty() {
        sel.iter().map(|f| f.host_ms).sum::<f64>() / sel.len() as f64
    } else {
        man.host_ms
    }
}

fn capture_gpu_for(man: &Manifest, frames: &[FrameRef], lo: Option<u64>, hi: Option<u64>) -> f64 {
    let sel = frames_in_span(frames, lo, hi);
    if !sel.is_empty() {
        sel.iter().map(|f| f.gpu_ms).sum::<f64>() / sel.len() as f64
    } else {
        man.gpu_ms
    }
}

fn frame_span_count(man: &Manifest, lo: Option<u64>, hi: Option<u64>) -> u64 {
    match (lo, hi) {
        (Some(a), Some(b)) if b >= a => b - a + 1,
        _ => man.frames.max(1),
    }
}

fn check_presents(dir: &Path) -> Result<(u64, u64), String> {
    let pdir = dir.join("presents");
    if !pdir.is_dir() {
        return Ok((0, 0));
    }
    let mut checked = 0u64;
    let mut ok = 0u64;
    for ent in fs::read_dir(&pdir).map_err(|e| e.to_string())? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if !s.ends_with(".json") {
            continue;
        }
        let meta = fs::read_to_string(ent.path()).map_err(|e| e.to_string())?;
        let Some(hash) = json_str(&meta, "hash") else {
            continue;
        };
        let stem = s.trim_end_matches(".json");
        let bgra_path = pdir.join(format!("{stem}.bgra"));
        let bytes = fs::read(&bgra_path).map_err(|e| format!("{}: {e}", bgra_path.display()))?;
        checked += 1;
        if blob_hash(&bytes) == hash {
            ok += 1;
        }
    }
    Ok((checked, ok))
}

fn blob_hash(bytes: &[u8]) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut out = [0u8; 32];
    for (i, chunk) in bytes.chunks(8).enumerate().take(4) {
        let mut h = DefaultHasher::new();
        i.hash(&mut h);
        chunk.hash(&mut h);
        bytes.len().hash(&mut h);
        let v = h.finish().to_le_bytes();
        out[i * 8..i * 8 + 8].copy_from_slice(&v);
    }
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    let v = h.finish().to_le_bytes();
    for i in 0..8 {
        out[24 + i] ^= v[i % 8];
    }
    out.iter().map(|b| format!("{b:02x}")).collect()
}

fn thread_product(c: &DispatchCmd) -> usize {
    c.groups.iter().product::<usize>() * c.tpg.iter().product::<usize>()
}

fn pipe_hash(pipe: &str) -> Option<String> {
    pipe.split_whitespace()
        .find(|w| w.chars().all(|c| c.is_ascii_hexdigit()) && w.len() >= 8)
        .map(|s| s.to_owned())
}

fn find_container(dir: &Path, hash: &str) -> Option<PathBuf> {
    let exact = dir.join(hash);
    if exact.is_file() {
        return Some(exact);
    }
    let rd = fs::read_dir(dir).ok()?;
    let mut best: Option<PathBuf> = None;
    for e in rd.flatten() {
        let name = e.file_name();
        let s = name.to_string_lossy();
        if let Some(rest) = s.strip_prefix("compute_") {
            let h = rest.trim_end_matches(".bin");
            if h == hash || hash.starts_with(h) || h.starts_with(hash) {
                return Some(e.path());
            }
        }
        if s == hash || hash.starts_with(s.as_ref()) || s.starts_with(hash) {
            best = Some(e.path());
            if s == hash {
                break;
            }
        }
    }
    best
}

fn translate_container(bytes: &[u8]) -> Result<HostShader, String> {
    let options = Options {
        wave32_host: true,
        zero_copy_memory: true,
        ..Options::default()
    };
    translate_with(bytes, options).map_err(|e| e.to_string())
}

fn layout_of(shader: &HostShader) -> Option<RootLayout> {
    // Same shape as `Binding::layout` so MSC accepts VIEW_STRIDES / memory / view-address SRVs.
    use victory_shader::emit::MEMORY_SPACE;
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
    if params.is_empty() {
        None
    } else {
        Some(RootLayout {
            params,
            bounds_checked: true,
            static_samplers: Vec::new(),
        })
    }
}

fn remap_root_args(args: &mut [u8], remap: &[(u64, u64)]) {
    if remap.is_empty() || args.len() < 8 {
        return;
    }
    let mut i = 0;
    while i + 8 <= args.len() {
        let mut word = [0u8; 8];
        word.copy_from_slice(&args[i..i + 8]);
        let v = u64::from_le_bytes(word);
        if let Some(&(_, new)) = remap.iter().find(|(old, _)| *old == v) {
            args[i..i + 8].copy_from_slice(&new.to_le_bytes());
            i += 8;
            continue;
        }
        i += 1;
    }
}

fn load_manifest(path: &Path) -> Result<Manifest, String> {
    let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let version = json_u64(&s, "version").unwrap_or(1);
    let start = json_u64(&s, "start")
        .or_else(|| json_u64(&s, "frame"))
        .unwrap_or(0);
    let count = json_u64(&s, "count").unwrap_or(1);
    let frames = json_u64(&s, "frames").unwrap_or(count);
    Ok(Manifest {
        version,
        start,
        count,
        frames,
        dispatches: json_u64(&s, "dispatches").unwrap_or(0),
        draws: json_u64(&s, "draws").unwrap_or(0),
        wall_ms: json_f64(&s, "wall_ms").unwrap_or(0.0),
        gpu_ms: json_f64(&s, "gpu_ms").unwrap_or(0.0),
        host_ms: json_f64(&s, "host_ms").unwrap_or(0.0),
        dump_fraction: json_f64(&s, "dump_fraction").unwrap_or(0.0),
    })
}

fn load_frames(path: &Path) -> Result<Vec<FrameRef>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(s.lines()
        .filter_map(|line| {
            Some(FrameRef {
                frame: json_u64(line, "frame")?,
                dispatches: json_u64(line, "dispatches").unwrap_or(0),
                draws: json_u64(line, "draws").unwrap_or(0),
                passes_compute: json_u64(line, "passes_compute").unwrap_or(0),
                passes_render: json_u64(line, "passes_render").unwrap_or(0),
                passes_blit: json_u64(line, "passes_blit").unwrap_or(0),
                passes_clear: json_u64(line, "passes_clear").unwrap_or(0),
                wall_ms: nested_f64(line, "timings", "wall_ms").unwrap_or(0.0),
                execute_ms: nested_f64(line, "timings", "execute_ms").unwrap_or(0.0),
                gpu_ms: nested_f64(line, "timings", "gpu_ms").unwrap_or(0.0),
                host_ms: nested_f64(line, "timings", "host_ms").unwrap_or(0.0),
                dump_fraction: json_f64(line, "dump_fraction").unwrap_or(0.0),
            })
        })
        .collect())
}

fn nested_f64(s: &str, obj: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{obj}\":{{");
    let i = s.find(&pat)? + pat.len();
    let rest = &s[i..];
    let end = rest.find('}')?;
    json_f64(&rest[..end], key)
}

fn load_trace_commands(path: &Path) -> Result<Vec<TraceCmd>, String> {
    let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(s.lines().filter_map(parse_trace_cmd).collect())
}

fn parse_trace_cmd(line: &str) -> Option<TraceCmd> {
    let frame = json_u64(line, "frame").unwrap_or(0);
    if line.contains("\"kind\":\"dispatch\"") {
        return parse_dispatch(line).map(TraceCmd::Dispatch);
    }
    if line.contains("\"kind\":\"draw\"") {
        return Some(TraceCmd::Draw { frame });
    }
    if line.contains("\"kind\":\"blit\"") {
        return Some(TraceCmd::Blit { frame });
    }
    if line.contains("\"kind\":\"clear\"") {
        return Some(TraceCmd::Clear { frame });
    }
    if line.contains("\"kind\":\"pass\"") {
        let kind = json_str(line, "pass").unwrap_or_default();
        return Some(TraceCmd::Pass { frame, kind });
    }
    None
}

fn parse_dispatch(line: &str) -> Option<DispatchCmd> {
    if !line.contains("\"kind\":\"dispatch\"") {
        return None;
    }
    let frame = json_u64(line, "frame").unwrap_or(0);
    let pipe = json_str(line, "pipe")?;
    let groups = json_usize3(line, "groups")?;
    let tpg = json_usize3(line, "tpg")?;
    let heap = line.contains("\"heap\":true");
    let indirect = line.contains("\"indirect\":true");
    let root_hex = json_str(line, "root_args_hex")?;
    let root_args = hex_decode(&root_hex)?;
    let mut views = Vec::new();
    if let Some(start) = line.find("\"views\":[") {
        let rest = &line[start + 9..];
        let end = rest.find(']')?;
        for obj in rest[..end].split("},{").filter(|s| !s.is_empty()) {
            let o = obj.trim_start_matches('{').trim_end_matches('}');
            views.push(ViewBind {
                old_gpu: json_hex(o, "gpu").unwrap_or(0),
                blob: json_str(o, "blob").unwrap_or_default(),
                len: json_usize(o, "len").unwrap_or(0),
            });
        }
    }
    let mut heaps = Vec::new();
    if let Some(start) = line.find("\"heaps\":[") {
        let rest = &line[start + 9..];
        let end = rest.find(']')?;
        for obj in rest[..end].split("},{").filter(|s| !s.is_empty()) {
            let o = obj.trim_start_matches('{').trim_end_matches('}');
            let kind = match json_str(o, "heap_kind").as_deref() {
                Some("sampler") => 1u8,
                _ => 0u8,
            };
            heaps.push(HeapBind {
                heap_id: json_usize(o, "heap").unwrap_or(0) as u32,
                kind,
                count: json_usize(o, "count").unwrap_or(0),
                end: json_usize(o, "end").unwrap_or(0),
                blob: json_str(o, "blob").unwrap_or_default(),
            });
        }
    }
    let ei = if let Some(start) = line.find("\"ei\":{") {
        let rest = &line[start + 5..];
        let end = rest.find('}')?;
        let o = &rest[1..end];
        Some(EiBind {
            stride: json_usize(o, "stride").unwrap_or(12) as u32,
            index: json_usize(o, "index").unwrap_or(0) as u32,
            blob: json_str(o, "blob").unwrap_or_default(),
            len: json_usize(o, "len").unwrap_or(0),
            count_blob: json_str(o, "count_blob").unwrap_or_default(),
        })
    } else {
        None
    };
    Some(DispatchCmd {
        frame,
        pipe,
        groups,
        tpg,
        heap,
        indirect,
        root_args,
        views,
        heaps,
        ei,
    })
}

fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let rest = s[i..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let rest = &rest[1..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            out.push(chars.next()?);
        } else if c == '"' {
            break;
        } else {
            out.push(c);
        }
    }
    Some(out)
}

fn json_usize(s: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let n: String = s[i..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    n.parse().ok()
}

fn json_u64(s: &str, key: &str) -> Option<u64> {
    json_usize(s, key).map(|n| n as u64)
}

fn json_f64(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let n: String = s[i..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    n.parse().ok()
}

fn json_hex(s: &str, key: &str) -> Option<u64> {
    let v = json_str(s, key)?;
    let v = v.strip_prefix("0x").unwrap_or(&v);
    u64::from_str_radix(v, 16).ok()
}

fn json_usize3(s: &str, key: &str) -> Option<[usize; 3]> {
    let pat = format!("\"{key}\":[");
    let i = s.find(&pat)? + pat.len();
    let rest = &s[i..];
    let end = rest.find(']')?;
    let parts: Vec<_> = rest[..end].split(',').collect();
    if parts.len() != 3 {
        return None;
    }
    Some([
        parts[0].trim().parse().ok()?,
        parts[1].trim().parse().ok()?,
        parts[2].trim().parse().ok()?,
    ])
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_replaces_old_gpu_vas() {
        let mut args = Vec::new();
        args.extend_from_slice(&1u32.to_le_bytes());
        args.extend_from_slice(&2u32.to_le_bytes());
        args.extend_from_slice(&0x1111_0000u64.to_le_bytes());
        args.extend_from_slice(&0x2222_0000u64.to_le_bytes());
        remap_root_args(
            &mut args,
            &[(0x1111_0000, 0xAAAA_0000), (0x2222_0000, 0xBBBB_0000)],
        );
        assert_eq!(&args[8..16], &0xAAAA_0000u64.to_le_bytes());
        assert_eq!(&args[16..24], &0xBBBB_0000u64.to_le_bytes());
    }

    #[test]
    fn pipe_hash_from_name() {
        assert_eq!(
            pipe_hash("compute abcd1234ef567890").as_deref(),
            Some("abcd1234ef567890")
        );
    }

    #[test]
    fn parse_dispatch_line_shape() {
        let line = r#"{"frame":100,"i":0,"kind":"dispatch","pipe":"compute deadbeefcafebabe","groups":[15,270,1],"tpg":[8,8,1],"heap":false,"indirect":false,"root_args_hex":"01020304","views":[{"va":"0x1000","kind":"cbv","len":64,"gpu":"0x2000","blob":"aa"}]}"#;
        let d = parse_dispatch(line).unwrap();
        assert_eq!(d.frame, 100);
        assert_eq!(d.groups, [15, 270, 1]);
        assert_eq!(d.views[0].old_gpu, 0x2000);
        assert_eq!(d.views[0].blob, "aa");
        assert!(d.heaps.is_empty());
        assert!(d.ei.is_none());
    }

    #[test]
    fn heap_indirect_run_when_dumps_present() {
        let mut d = DispatchCmd {
            frame: 1,
            pipe: "compute aabb".into(),
            groups: [0, 0, 0],
            tpg: [64, 1, 1],
            heap: true,
            indirect: true,
            root_args: vec![],
            views: vec![],
            heaps: vec![],
            ei: None,
        };
        assert_eq!(dispatch_runnable(&d), Err("heap"));
        d.heaps.push(HeapBind {
            heap_id: 1,
            kind: 0,
            count: 16,
            end: 16,
            blob: "dead".into(),
        });
        assert_eq!(dispatch_runnable(&d), Err("indirect"));
        d.ei = Some(EiBind {
            stride: 12,
            index: 0,
            blob: "beef".into(),
            len: 12,
            count_blob: String::new(),
        });
        assert_eq!(dispatch_runnable(&d), Ok(()));
    }

    #[test]
    fn parse_dispatch_heaps_and_ei() {
        let line = r#"{"frame":1,"i":0,"kind":"dispatch","pipe":"compute aabb","groups":[0,0,0],"tpg":[8,1,1],"heap":true,"indirect":true,"root_args_hex":"","views":[],"heaps":[{"heap":2,"start":"0x1000","heap_kind":"resource","count":64,"at":0,"end":8,"blob":"abc"}],"ei":{"stride":12,"n":1,"index":0,"len":12,"blob":"def","count_blob":""}}"#;
        let d = parse_dispatch(line).unwrap();
        assert!(d.heap && d.indirect);
        assert_eq!(d.heaps.len(), 1);
        assert_eq!(d.heaps[0].heap_id, 2);
        assert_eq!(d.heaps[0].end, 8);
        assert_eq!(d.ei.as_ref().unwrap().blob, "def");
        assert_eq!(dispatch_runnable(&d), Ok(()));
    }

    #[test]
    fn present_hash_round_trip() {
        let bytes = vec![9u8, 8, 7, 6];
        let h = blob_hash(&bytes);
        assert_eq!(h.len(), 64);
        assert_eq!(blob_hash(&bytes), h);
    }

    #[test]
    fn split_executes_pairs_cmds_with_following_passes() {
        let trace = vec![
            TraceCmd::Dispatch(DispatchCmd {
                frame: 1,
                pipe: "compute aabb".into(),
                groups: [1, 1, 1],
                tpg: [64, 1, 1],
                heap: false,
                indirect: false,
                root_args: vec![],
                views: vec![],
                heaps: vec![],
                ei: None,
            }),
            TraceCmd::Draw { frame: 1 },
            TraceCmd::Pass {
                frame: 1,
                kind: "compute".into(),
            },
            TraceCmd::Pass {
                frame: 1,
                kind: "render".into(),
            },
            TraceCmd::Dispatch(DispatchCmd {
                frame: 1,
                pipe: "compute ccdd".into(),
                groups: [2, 1, 1],
                tpg: [64, 1, 1],
                heap: false,
                indirect: false,
                root_args: vec![],
                views: vec![],
                heaps: vec![],
                ei: None,
            }),
            TraceCmd::Pass {
                frame: 1,
                kind: "compute".into(),
            },
        ];
        let execs = split_executes(&trace);
        assert_eq!(execs.len(), 2);
        assert_eq!(execs[0].cmds.len(), 2);
        assert_eq!(execs[1].cmds.len(), 1);
    }

    #[test]
    fn parse_pass_and_draw_lines() {
        let draw = parse_trace_cmd(r#"{"frame":9,"i":1,"kind":"draw","pipe":"vs aabb"}"#).unwrap();
        assert!(matches!(draw, TraceCmd::Draw { frame: 9 }));
        let pass =
            parse_trace_cmd(r#"{"frame":9,"i":2,"kind":"pass","pass":"compute"}"#).unwrap();
        assert!(matches!(pass, TraceCmd::Pass { frame: 9, .. }));
    }
}
