//! Offline replay of a `VICTORY_TRACE_FRAME` / `VICTORY_TRACE_RUN` dump through
//! `Metal::submit_passes` (GPU) and host remap/prep timing (CPU), with optional
//! present-hash checks (memory/correctness).

use crate::mem::Region;
use crate::metal::{Buffer, Metal, Pipeline};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use victory_backend::backend::{
    ComputeBackend, Dispatch, HeapAccess, Heaps, RootArgs, RootLayout, RootParam,
};
use victory_backend::resources::{GraphicsBackend, Pass, PassSubmission};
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
struct DispatchCmd {
    frame: u64,
    pipe: String,
    groups: [usize; 3],
    tpg: [usize; 3],
    heap: bool,
    indirect: bool,
    root_args: Vec<u8>,
    views: Vec<ViewBind>,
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
             [--containers dir] [--cpu|--gpu|--memory] [--frames A-B] [--no-reuse-blobs]"
        );
        std::process::exit(2);
    };
    match replay(
        &dir,
        &containers,
        iters,
        fat_only,
        pipe_filter.as_deref(),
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
        "  replay:  mode={mode} dispatches={} draws_seen={} passes_seen={} skipped_heap={} skipped_indirect={} skipped_shader={} reused_blobs={} wall_ms={:.3} host_ms={:.3} gpu_ms={:.3}",
        r.dispatches,
        r.draws_seen,
        r.passes_seen,
        r.skipped_heap,
        r.skipped_indirect,
        r.skipped_missing_shader,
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
    mode: Mode,
    frame_lo: Option<u64>,
    frame_hi: Option<u64>,
    reuse_blobs: bool,
) -> Result<ReplayReport, String> {
    let man = load_manifest(&dir.join("manifest.json"))?;
    let frame_refs = load_frames(&dir.join("frames.jsonl")).unwrap_or_default();
    let mut cmds = load_commands(&dir.join("commands.jsonl"))?;
    let draws_seen = count_kind_lines(&dir.join("commands.jsonl"), "\"kind\":\"draw\"")?;
    let passes_seen = count_kind_lines(&dir.join("commands.jsonl"), "\"kind\":\"pass\"")?;

    if let (Some(lo), Some(hi)) = (frame_lo, frame_hi) {
        cmds.retain(|c| c.frame >= lo && c.frame <= hi);
    }
    if let Some(f) = pipe_filter {
        cmds.retain(|c| c.pipe.contains(f));
    }
    if fat_only {
        cmds.sort_by_key(|c| std::cmp::Reverse(thread_product(c)));
        cmds.truncate(32);
    }

    let (present_checked, present_ok) = check_presents(dir)?;

    if mode == Mode::Memory {
        let host = Instant::now();
        let mut bytes = 0u64;
        for cmd in &cmds {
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
            frames: man.frames.max(1),
            dispatches: cmds.len() as u64,
            draws_seen,
            passes_seen,
            skipped_heap: 0,
            skipped_indirect: 0,
            skipped_missing_shader: 0,
            wall_ms: host_ms,
            host_ms,
            gpu_ms: 0.0,
            capture_wall_ms: avg_wall(&man, &frame_refs),
            capture_host_ms: avg_host(&man, &frame_refs),
            capture_gpu_ms: avg_gpu(&man, &frame_refs),
            capture_dispatches: capture_dispatch_target(&man, &cmds, fat_only, pipe_filter.is_some()),
            dump_fraction: man.dump_fraction,
            present_checked,
            present_ok,
            cpu_only: false,
            memory_only: true,
            reused_blobs: 0,
        });
    }

    let metal = Metal::new().map_err(|e| e.to_string())?;
    let queue = metal.create_queue().map_err(|e| e.to_string())?;
    let fence = metal.create_fence(0).map_err(|e| e.to_string())?;

    let mut skipped_heap = 0u64;
    let mut skipped_indirect = 0u64;
    let mut skipped_missing_shader = 0u64;
    let mut ran = 0u64;
    let mut reused_blobs = 0u64;
    let mut gpu_ms = 0.0f64;
    let mut host_ms = 0.0f64;
    let wall = Instant::now();

    let mut regions: Vec<Region> = Vec::new();
    let mut pso_cache: HashMap<String, Pipeline> = HashMap::new();
    let page = crate::mem::page_size();
    let cpu_only = mode == Mode::Cpu;

    for round in 0..iters.max(1) {
        let mut signal = 1u64;
        // Index pool: blob id → index into `owned` (stable for the round so Dispatch can borrow).
        let mut blob_idx: HashMap<String, usize> = HashMap::new();
        let mut owned: Vec<(Buffer, u64)> = Vec::new();
        for cmd in &cmds {
            if cmd.heap {
                skipped_heap += 1;
                continue;
            }
            if cmd.indirect {
                skipped_indirect += 1;
                continue;
            }
            let host_t0 = Instant::now();
            let Some(hash) = pipe_hash(&cmd.pipe) else {
                skipped_missing_shader += 1;
                continue;
            };
            let pso = if let Some(p) = pso_cache.get(&hash) {
                p
            } else {
                let Some(path) = find_container(containers, &hash) else {
                    skipped_missing_shader += 1;
                    continue;
                };
                let bytes = match fs::read(&path) {
                    Ok(b) => b,
                    Err(_) => {
                        skipped_missing_shader += 1;
                        continue;
                    }
                };
                let shader = match translate_container(&bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        skipped_missing_shader += 1;
                        continue;
                    }
                };
                let layout = layout_of(&shader);
                let made = match layout {
                    Some(ref l) => metal.create_compute_pipeline_with(&shader.dxil, l),
                    None => metal.create_compute_pipeline(&shader.dxil),
                };
                let Ok(pso) = made else {
                    skipped_missing_shader += 1;
                    continue;
                };
                metal.name_pipeline(&pso, &cmd.pipe);
                pso_cache.insert(hash.clone(), pso);
                pso_cache.get(&hash).unwrap()
            };

            let mut idxs: Vec<usize> = Vec::new();
            let mut remap: Vec<(u64, u64)> = Vec::new();
            for v in &cmd.views {
                if v.blob.is_empty() || v.len == 0 {
                    continue;
                }
                let idx = if reuse_blobs {
                    if let Some(&i) = blob_idx.get(&v.blob) {
                        reused_blobs += 1;
                        i
                    } else {
                        let path = dir.join("resources").join(&v.blob);
                        let bytes = match fs::read(&path) {
                            Ok(b) => b,
                            Err(_) => continue,
                        };
                        let len = bytes.len().next_multiple_of(page).max(page);
                        let Some(region) = Region::new(len, None) else {
                            continue;
                        };
                        // SAFETY: region is writable for `len`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.ptr, bytes.len());
                        }
                        let buf = metal
                            .wrap_title_memory(region.ptr, region.len)
                            .map_err(|e| e.to_string())?;
                        let new_gpu = metal.gpu_address(&buf, region.ptr);
                        let i = owned.len();
                        owned.push((buf, new_gpu));
                        regions.push(region);
                        blob_idx.insert(v.blob.clone(), i);
                        i
                    }
                } else {
                    let path = dir.join("resources").join(&v.blob);
                    let bytes = match fs::read(&path) {
                        Ok(b) => b,
                        Err(_) => continue,
                    };
                    let len = bytes.len().next_multiple_of(page).max(page);
                    let Some(region) = Region::new(len, None) else {
                        continue;
                    };
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.ptr, bytes.len());
                    }
                    let buf = metal
                        .wrap_title_memory(region.ptr, region.len)
                        .map_err(|e| e.to_string())?;
                    let new_gpu = metal.gpu_address(&buf, region.ptr);
                    let i = owned.len();
                    owned.push((buf, new_gpu));
                    regions.push(region);
                    i
                };
                if v.old_gpu != 0 {
                    remap.push((v.old_gpu, owned[idx].1));
                }
                idxs.push(idx);
            }
            let mut root = RootArgs(cmd.root_args.clone());
            remap_root_args(&mut root.0, &remap);
            host_ms += host_t0.elapsed().as_secs_f64() * 1e3;

            if cpu_only {
                ran += 1;
                continue;
            }

            let resources: Vec<&Buffer> = idxs.iter().map(|&i| &owned[i].0).collect();
            let dispatch = Dispatch {
                pipeline: pso,
                root,
                resources,
                heaps: Heaps::default(),
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    ranges: &[],
                },
                groups: cmd.groups,
                threads_per_group: cmd.tpg,
                indirect: None,
                count: None,
            };
            let t0 = Instant::now();
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Compute(std::slice::from_ref(&dispatch))],
                        signals: &[(&fence, signal)],
                    },
                )
                .map_err(|e| format!("submit: {e:?}"))?;
            if !metal.wait(&fence, signal, 120_000) {
                return Err(format!("fence wait timeout signal={signal} round={round}"));
            }
            gpu_ms += t0.elapsed().as_secs_f64() * 1e3;
            ran += 1;
            signal += 1;
        }
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
    let n = iters.max(1) as f64;
    Ok(ReplayReport {
        frames: man.frames.max(1),
        dispatches: ran / iters.max(1) as u64,
        draws_seen,
        passes_seen,
        skipped_heap: skipped_heap / iters.max(1) as u64,
        skipped_indirect: skipped_indirect / iters.max(1) as u64,
        skipped_missing_shader: skipped_missing_shader / iters.max(1) as u64,
        wall_ms: wall_ms / n,
        host_ms: host_ms / n,
        gpu_ms: gpu_ms / n,
        capture_wall_ms: avg_wall(&man, &frame_refs),
        capture_host_ms: avg_host(&man, &frame_refs),
        capture_gpu_ms: avg_gpu(&man, &frame_refs),
        capture_dispatches: capture_dispatch_target(&man, &cmds, fat_only, pipe_filter.is_some()),
        dump_fraction: man.dump_fraction,
        present_checked,
        present_ok,
        cpu_only,
        memory_only: false,
        reused_blobs: reused_blobs / iters.max(1) as u64,
    })
}

fn capture_dispatch_target(
    man: &Manifest,
    cmds: &[DispatchCmd],
    fat_only: bool,
    filtered: bool,
) -> u64 {
    if fat_only || filtered {
        cmds.len() as u64
    } else {
        man.dispatches
    }
}

fn avg_wall(man: &Manifest, frames: &[FrameRef]) -> f64 {
    if !frames.is_empty() {
        frames.iter().map(|f| f.wall_ms).sum::<f64>() / frames.len() as f64
    } else {
        man.wall_ms
    }
}

fn avg_host(man: &Manifest, frames: &[FrameRef]) -> f64 {
    if !frames.is_empty() {
        frames.iter().map(|f| f.host_ms).sum::<f64>() / frames.len() as f64
    } else {
        man.host_ms
    }
}

fn avg_gpu(man: &Manifest, frames: &[FrameRef]) -> f64 {
    if !frames.is_empty() {
        frames.iter().map(|f| f.gpu_ms).sum::<f64>() / frames.len() as f64
    } else {
        man.gpu_ms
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

fn count_kind_lines(path: &Path, needle: &str) -> Result<u64, String> {
    if !path.exists() {
        return Ok(0);
    }
    let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(s.lines().filter(|l| l.contains(needle)).count() as u64)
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
            space: 0,
        });
    }
    for &r in &shader.root_uavs {
        params.push(RootParam::Uav {
            register: u32::from(r),
            space: 0,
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

fn load_commands(path: &Path) -> Result<Vec<DispatchCmd>, String> {
    let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(s.lines().filter_map(parse_dispatch).collect())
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
    Some(DispatchCmd {
        frame,
        pipe,
        groups,
        tpg,
        heap,
        indirect,
        root_args,
        views,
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
    }

    #[test]
    fn present_hash_round_trip() {
        let bytes = vec![9u8, 8, 7, 6];
        let h = blob_hash(&bytes);
        assert_eq!(h.len(), 64);
        assert_eq!(blob_hash(&bytes), h);
    }
}
