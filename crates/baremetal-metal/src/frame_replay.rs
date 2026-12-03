//! Offline GPU frame replay: snapshot Metal resources for `BAREMETAL_FRAME_CAPTURE` and resubmit.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use baremetal_backend::backend::{ComputeBackend, Dispatch, Heaps, RootArgs};
use baremetal_backend::resources::{
    Format, GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend, TextureDesc,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLResource, MTLTexture};

use crate::gfx::{Heap, Texture};
use crate::metal::{Buffer, Metal, Pipeline};

fn pipe_dxil() -> &'static Mutex<HashMap<usize, PipeBytes>> {
    static PIPE_DXIL: OnceLock<Mutex<HashMap<usize, PipeBytes>>> = OnceLock::new();
    PIPE_DXIL.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Clone)]
struct PipeBytes {
    name: String,
    dxil: Vec<u8>,
}

pub fn note_compute_dxil(pso: &Pipeline, name: &str, dxil: &[u8]) {
    if std::env::var_os("BAREMETAL_FRAME_CAPTURE").is_none() {
        return;
    }
    let key = Retained::as_ptr(&pso.0) as *const u8 as usize;
    pipe_dxil().lock().unwrap_or_else(|e| e.into_inner()).insert(
        key,
        PipeBytes {
            name: name.to_string(),
            dxil: dxil.to_vec(),
        },
    );
}

pub struct BufferSnap {
    pub gpu: u64,
    pub len: usize,
    pub bytes: Vec<u8>,
}

pub struct TextureSnap {
    pub format: Format,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub row_pitch: usize,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct HeapEntrySnap {
    pub index: usize,
    pub kind: &'static str,
    pub resource_ptr: usize,
    pub words: [u64; 3],
}

pub struct HeapSnap {
    pub kind: HeapKind,
    pub count: usize,
    pub entries: Vec<HeapEntrySnap>,
}

pub fn buffer_id(b: &Buffer) -> usize {
    &*b.buf as *const ProtocolObject<dyn MTLBuffer> as *const () as usize
}

pub fn texture_id(t: &Texture) -> usize {
    let tex: &ProtocolObject<dyn MTLTexture> = &*t.tex;
    tex as *const ProtocolObject<dyn MTLTexture> as *const () as usize
}

fn res_ptr(r: &ProtocolObject<dyn MTLResource>) -> usize {
    r as *const ProtocolObject<dyn MTLResource> as *const () as usize
}

pub fn heap_id(h: &Heap) -> usize {
    h as *const Heap as usize
}

pub fn snap_buffer(metal: &Metal, buf: &Buffer) -> BufferSnap {
    let len = buf.buf.length() as usize;
    let gpu = ComputeBackend::gpu_address(metal, buf, buf.base);
    // SAFETY: mapped title buffer of `len` bytes, live for the Pass.
    let bytes = unsafe { std::slice::from_raw_parts(buf.base, len).to_vec() };
    BufferSnap { gpu, len, bytes }
}

pub fn snap_texture(metal: &Metal, tex: &Texture) -> TextureSnap {
    let width = tex.tex.width() as usize;
    let height = tex.tex.height() as usize;
    let depth = tex.tex.depth() as usize;
    let format = tex.format();
    let row_pitch = format.row_bytes(width.max(1));
    let rows = height.max(1).div_ceil(format.block().0);
    let slice_pitch = row_pitch * rows;
    let need = if depth > 1 { slice_pitch * depth } else { slice_pitch };
    let mut bytes = vec![0u8; need];
    metal.read_texture(tex, 0, 0, &mut bytes, row_pitch, slice_pitch);
    TextureSnap {
        format,
        width,
        height,
        depth,
        row_pitch,
        bytes,
    }
}

pub fn snap_heap(heap: &Heap) -> HeapSnap {
    let count = heap.count;
    let kind = heap.kind;
    let mut entries = Vec::new();
    for index in 0..count {
        let words = heap.argument_words(index);
        let Some(raw) = heap.entry_resource(index) else {
            continue;
        };
        // SAFETY: NonNull from a live heap entry retain.
        let r = unsafe { raw.as_ref() };
        let kind_s = if words[1] != 0 {
            "texture"
        } else if words[2] == 0 {
            "null"
        } else {
            "buffer"
        };
        entries.push(HeapEntrySnap {
            index,
            kind: kind_s,
            resource_ptr: res_ptr(r),
            words,
        });
    }
    HeapSnap { kind, count, entries }
}

pub fn pipeline_name(metal: &Metal, p: &Pipeline) -> String {
    let key = Retained::as_ptr(&p.0) as *const u8 as usize;
    if let Some(n) = metal.pipe_names.borrow().get(&key) {
        return n.clone();
    }
    pipe_dxil()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("{key:#x}"))
}

pub fn pipeline_dxil(p: &Pipeline) -> Option<(String, Vec<u8>)> {
    let key = Retained::as_ptr(&p.0) as *const u8 as usize;
    pipe_dxil()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .map(|p| (p.name.clone(), p.dxil.clone()))
}

#[derive(Clone, Debug, Default)]
pub struct ReplayTiming {
    pub frame_ms: Vec<f64>,
}

impl ReplayTiming {
    pub fn noise_band(samples: &[f64]) -> (f64, f64, f64) {
        if samples.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut v = samples.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        (v[0], v[n / 2], v[n - 1])
    }
}

pub struct ReplayBuffer {
    pub id: u32,
    pub gpu_at_capture: u64,
    pub bytes: Vec<u8>,
}

pub struct ReplayTexture {
    pub id: u32,
    pub format: Format,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub bytes: Vec<u8>,
    pub row_pitch: usize,
}

pub struct ReplayPipe {
    pub id: u32,
    pub name: String,
    pub dxil: Vec<u8>,
}

pub struct ReplayHeap {
    pub id: u32,
    pub kind: HeapKind,
    pub count: usize,
    pub entries: Vec<(usize, u32, [u64; 3])>,
}

pub struct ReplayDispatch {
    pub pipe_id: u32,
    pub root: Vec<u8>,
    pub resource_ids: Vec<u32>,
    pub heap_ids: (Option<u32>, Option<u32>),
    pub groups: [usize; 3],
    pub threads_per_group: [usize; 3],
    pub barrier_before: bool,
}

pub struct ReplayPassOwned {
    pub kind: String,
    pub dispatches: Vec<ReplayDispatch>,
}

pub struct ReplaySubmission {
    pub passes: Vec<ReplayPassOwned>,
}

pub struct ReplayCapture {
    pub buffers: Vec<ReplayBuffer>,
    pub textures: Vec<ReplayTexture>,
    pub pipes: Vec<ReplayPipe>,
    pub heaps: Vec<ReplayHeap>,
    pub submissions: Vec<ReplaySubmission>,
    pub live_gpu_ms: Option<f64>,
}

fn format_from_name(s: &str) -> Format {
    use Format::*;
    match s {
        "Rgba8Unorm" => Rgba8Unorm,
        "Rgba8UnormSrgb" => Rgba8UnormSrgb,
        "Bgra8Unorm" => Bgra8Unorm,
        "Bgra8UnormSrgb" => Bgra8UnormSrgb,
        "Rgba16Float" => Rgba16Float,
        "R32Float" => R32Float,
        "D32Float" => D32Float,
        "D32FloatS8" => D32FloatS8,
        "R8Unorm" => R8Unorm,
        "Rg16Float" => Rg16Float,
        "Rgba32Float" => Rgba32Float,
        "Rg32Float" => Rg32Float,
        "R32Uint" => R32Uint,
        _ => Rgba8Unorm,
    }
}

fn heap_kind_from(s: &str) -> HeapKind {
    if s.eq_ignore_ascii_case("sampler") {
        HeapKind::Sampler
    } else {
        HeapKind::Resource
    }
}

pub fn load_replay_capture(dir: &Path) -> Result<ReplayCapture, String> {
    let res = dir.join("resources");
    if !res.join("complete").is_file() {
        return Err("resources/complete missing".into());
    }
    let index_text = std::fs::read_to_string(res.join("index.json")).map_err(|e| e.to_string())?;
    let mut buffers = Vec::new();
    let mut textures = Vec::new();
    let mut pipes = Vec::new();
    let mut heaps = Vec::new();
    for line in index_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let kind = parts.next().unwrap_or("");
        let id: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        match kind {
            "buffer" => {
                let gpu: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                let bytes = std::fs::read(res.join(format!("id_{id:04}.bin"))).map_err(|e| e.to_string())?;
                buffers.push(ReplayBuffer {
                    id,
                    gpu_at_capture: gpu,
                    bytes,
                });
            }
            "texture" => {
                let format = format_from_name(parts.next().unwrap_or("Rgba8Unorm"));
                let width: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
                let height: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
                let depth: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
                let row_pitch: usize = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(format.row_bytes(width));
                let bytes = std::fs::read(res.join(format!("id_{id:04}.bin"))).unwrap_or_default();
                textures.push(ReplayTexture {
                    id,
                    format,
                    width,
                    height,
                    depth,
                    bytes,
                    row_pitch,
                });
            }
            "pipe" => {
                let name = parts.next().unwrap_or("?").to_string();
                let dxil = std::fs::read(res.join(format!("id_{id:04}.bin"))).unwrap_or_default();
                pipes.push(ReplayPipe { id, name, dxil });
            }
            "heap" => {
                let hk = heap_kind_from(parts.next().unwrap_or("resource"));
                let count: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                let meta = std::fs::read_to_string(res.join(format!("id_{id:04}.meta"))).unwrap_or_default();
                let mut entries = Vec::new();
                for el in meta.lines() {
                    let mut p = el.split_whitespace();
                    if p.next() != Some("entry") {
                        continue;
                    }
                    let index: usize = p.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let rid: u32 = p.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let w0: u64 = p.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let w1: u64 = p.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let w2: u64 = p.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    entries.push((index, rid, [w0, w1, w2]));
                }
                heaps.push(ReplayHeap {
                    id,
                    kind: hk,
                    count,
                    entries,
                });
            }
            _ => {}
        }
    }
    let recipes = res.join("recipes.jsonl");
    let mut submissions = Vec::new();
    if recipes.is_file() {
        let text = std::fs::read_to_string(&recipes).map_err(|e| e.to_string())?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            submissions.push(parse_recipe_line(line));
        }
    }
    let live_gpu_ms = std::fs::read_to_string(dir.join("live_gpu.json")).ok().and_then(|t| {
        t.split("\"gpu_ms\"")
            .nth(1)?
            .trim()
            .trim_start_matches(':')
            .trim()
            .split(|c: char| !c.is_ascii_digit() && c != '.')
            .next()?
            .parse()
            .ok()
    });
    Ok(ReplayCapture {
        buffers,
        textures,
        pipes,
        heaps,
        submissions,
        live_gpu_ms,
    })
}

fn parse_recipe_line(line: &str) -> ReplaySubmission {
    let mut passes = Vec::new();
    for part in line.split('|') {
        let part = part.trim();
        if !part.starts_with("pass ") {
            continue;
        }
        let kind = part.split_whitespace().nth(1).unwrap_or("compute").to_string();
        let mut dispatches = Vec::new();
        if kind == "compute" {
            let mut d = ReplayDispatch {
                pipe_id: 0,
                root: Vec::new(),
                resource_ids: Vec::new(),
                heap_ids: (None, None),
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                barrier_before: false,
            };
            for tok in part.split_whitespace() {
                if tok == "barrier=1" {
                    d.barrier_before = true;
                }
                if let Some(v) = tok.strip_prefix("pipe=") {
                    d.pipe_id = v.parse().unwrap_or(0);
                }
                if let Some(v) = tok.strip_prefix("root_hex=") {
                    d.root = hex_decode(v);
                }
                if let Some(v) = tok.strip_prefix("groups=") {
                    let g: Vec<_> = v.split('x').filter_map(|s| s.parse().ok()).collect();
                    if g.len() == 3 {
                        d.groups = [g[0], g[1], g[2]];
                    }
                }
                if let Some(v) = tok.strip_prefix("threads=") {
                    let g: Vec<_> = v.split('x').filter_map(|s| s.parse().ok()).collect();
                    if g.len() == 3 {
                        d.threads_per_group = [g[0], g[1], g[2]];
                    }
                }
                if let Some(v) = tok.strip_prefix("res=") {
                    d.resource_ids = v.split(',').filter_map(|s| s.parse().ok()).collect();
                }
                if let Some(v) = tok.strip_prefix("heaps=") {
                    let mut h = v.split(',');
                    d.heap_ids = (
                        h.next().and_then(|s| s.parse().ok()).filter(|&x| x != 0),
                        h.next().and_then(|s| s.parse().ok()).filter(|&x| x != 0),
                    );
                }
            }
            dispatches.push(d);
        }
        passes.push(ReplayPassOwned { kind, dispatches });
    }
    ReplaySubmission { passes }
}

fn hex_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if let (Some(h), Some(l)) = (from_hex(bytes[i]), from_hex(bytes[i + 1])) {
            out.push((h << 4) | l);
        }
        i += 2;
    }
    out
}

fn from_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn patch_root_args(root: &mut [u8], old_bases: &[(u64, u64, usize)]) {
    if root.len() < 8 {
        return;
    }
    for i in (0..root.len() - 7).step_by(8) {
        let mut b = [0u8; 8];
        b.copy_from_slice(&root[i..i + 8]);
        let val = u64::from_le_bytes(b);
        for &(old_gpu, new_gpu, len) in old_bases {
            if val >= old_gpu && val < old_gpu + len as u64 {
                let patched = new_gpu + (val - old_gpu);
                root[i..i + 8].copy_from_slice(&patched.to_le_bytes());
                break;
            }
        }
    }
}

pub fn replay_gpu(dir: &Path, repeats: u32) -> Result<Vec<String>, String> {
    let cap = load_replay_capture(dir)?;
    if cap.submissions.is_empty() {
        return Err("no recipes.jsonl submissions to replay".into());
    }
    // SAFETY: replay process; set before Metal switch sites initialize.
    unsafe { std::env::set_var("BAREMETAL_PASS_TIMING", "1") };
    let metal = Metal::new()?;
    let queue = metal.create_queue()?;
    let mut buf_map: HashMap<u32, Buffer> = HashMap::new();
    let mut old_bases: Vec<(u64, u64, usize)> = Vec::new();
    for b in &cap.buffers {
        let (buf, ptr) = metal.host_buffer(b.bytes.len().max(1))?;
        // SAFETY: host_buffer mapping of that length.
        unsafe {
            std::ptr::copy_nonoverlapping(b.bytes.as_ptr(), ptr, b.bytes.len());
        }
        let new_gpu = ComputeBackend::gpu_address(&metal, &buf, buf.base);
        old_bases.push((b.gpu_at_capture, new_gpu, b.bytes.len()));
        buf_map.insert(b.id, buf);
    }
    let mut tex_map: HashMap<u32, Texture> = HashMap::new();
    for t in &cap.textures {
        let mut desc = TextureDesc::d2(t.format, t.width.max(1), t.height.max(1));
        if t.depth > 1 {
            desc.depth_or_layers = t.depth;
        }
        let tex = metal.create_texture(&desc)?;
        if !t.bytes.is_empty() {
            let rows = t.height.max(1).div_ceil(t.format.block().0);
            let slice = t.row_pitch * rows;
            metal.upload_texture(&tex, 0, 0, &t.bytes, t.row_pitch, slice);
        }
        tex_map.insert(t.id, tex);
    }
    let mut pipe_map: HashMap<u32, Pipeline> = HashMap::new();
    for p in &cap.pipes {
        if p.dxil.is_empty() {
            continue;
        }
        match metal.create_compute_pipeline(&p.dxil) {
            Ok(pipe) => {
                metal.name_pipeline(&pipe, &p.name);
                pipe_map.insert(p.id, pipe);
            }
            Err(e) => tracing::warn!(name = %p.name, error = %e, "frame replay: pipeline create failed"),
        }
    }
    let mut heap_map: HashMap<u32, Heap> = HashMap::new();
    for h in &cap.heaps {
        let heap = metal.create_heap(h.kind, h.count.max(1))?;
        for &(index, rid, words) in &h.entries {
            if words[1] == 0 {
                if let Some(buf) = buf_map.get(&rid) {
                    let size = words[2].min(u32::MAX as u64) as u32;
                    metal.write_buffer(&heap, index, buf, buf.base, size);
                }
            } else if let Some(tex) = tex_map.get(&rid) {
                metal.write_texture(&heap, index, tex, 0.0);
            }
        }
        heap_map.insert(h.id, heap);
    }

    let mut timing = ReplayTiming::default();
    let repeats = repeats.max(1);
    for _ in 0..repeats {
        let mut frame_ms = 0.0f64;
        for sub in &cap.submissions {
            let mut owned_roots: Vec<Vec<u8>> = Vec::new();
            let mut dispatches_store: Vec<Vec<Dispatch<'_, Metal>>> = Vec::new();
            for p in &sub.passes {
                if p.kind != "compute" {
                    continue;
                }
                let mut ds = Vec::new();
                for d in &p.dispatches {
                    let Some(pipe) = pipe_map.get(&d.pipe_id) else {
                        continue;
                    };
                    let mut root = d.root.clone();
                    patch_root_args(&mut root, &old_bases);
                    owned_roots.push(root);
                    let root_ref = owned_roots.last().unwrap().clone();
                    let resources: Vec<&Buffer> = d
                        .resource_ids
                        .iter()
                        .filter_map(|id| buf_map.get(id))
                        .collect();
                    let heaps = Heaps {
                        resource: d.heap_ids.0.and_then(|id| heap_map.get(&id)),
                        sampler: d.heap_ids.1.and_then(|id| heap_map.get(&id)),
                    };
                    ds.push(Dispatch {
                        pipeline: pipe,
                        root: RootArgs(root_ref),
                        resources,
                        heaps,
                        heap_access: Default::default(),
                        groups: d.groups,
                        threads_per_group: d.threads_per_group,
                        indirect: None,
                        count: None,
                        barrier_before: d.barrier_before,
                    });
                }
                if !ds.is_empty() {
                    dispatches_store.push(ds);
                }
            }
            if dispatches_store.is_empty() {
                continue;
            }
            let passes: Vec<Pass<'_, Metal>> = dispatches_store
                .iter()
                .map(|ds| Pass::Compute(ds.as_slice()))
                .collect();
            let t0 = std::time::Instant::now();
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[],
            };
            let _ = metal.submit_passes(&queue, &work);
            std::thread::sleep(Duration::from_millis(2));
            frame_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        timing.frame_ms.push(frame_ms);
    }

    let (fmin, fmed, fmax) = ReplayTiming::noise_band(&timing.frame_ms);
    let mut lines = vec![
        format!(
            "replay_submissions={} buffers={} textures={} pipes={} heaps={}",
            cap.submissions.len(),
            cap.buffers.len(),
            cap.textures.len(),
            cap.pipes.len(),
            cap.heaps.len()
        ),
        format!("repeats={repeats}"),
        format!("frame_gpu_ms min={fmin:.3} median={fmed:.3} max={fmax:.3}"),
    ];
    if let Some(live) = cap.live_gpu_ms {
        let delta = ((fmed - live) / live * 100.0).abs();
        let gate = if delta <= 10.0 { "PASS" } else { "FAIL" };
        lines.push(format!(
            "gate: {gate} replay_median={fmed:.3} live_gpu={live:.3} delta_pct={delta:.2}"
        ));
    } else {
        lines.push("gate: BLOCKED no live_gpu.json in capture".into());
    }
    for (i, ms) in timing.frame_ms.iter().enumerate() {
        lines.push(format!("repeat[{i}] frame_ms={ms:.3}"));
    }
    Ok(lines)
}

pub fn replay_with_env(dir: &Path, repeats: u32, sets: &[(String, String)]) -> Result<Vec<String>, String> {
    for (k, v) in sets {
        // SAFETY: single-threaded replay setup before Metal switch sites initialize.
        unsafe { std::env::set_var(k, v) };
    }
    replay_gpu(dir, repeats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip() {
        let b = [0x12u8, 0xab, 0x00, 0xff];
        assert_eq!(hex_decode(&hex_encode(&b)), b);
    }

    #[test]
    fn noise_band_orders() {
        let (mn, med, mx) = ReplayTiming::noise_band(&[3.0, 1.0, 2.0]);
        assert_eq!((mn, med, mx), (1.0, 2.0, 3.0));
    }
}
