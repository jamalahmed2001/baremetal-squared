//! Offline host-mirror replay (`victory replay-host <dir>`).
//! Loads `VICTORY_TRACE_HOST` dumps and drives `remirror_tables` without the game.

#![cfg(target_os = "macos")]

use super::change_proportional;
use super::host::{DescriptorBackend, NativeHost};
use super::list::{Binding, NativeHeap, Records, Root};
use super::memory::{PoolInfo, PoolObserver};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use victory_backend::backend::{ComputeBackend, RootLayout, Submission};
use victory_backend::resources::*;
use victory_metal::frame_time::{self, Metric};

const VIEW_CAP: usize = 256 * 1024;

#[derive(Default)]
struct Recording {
    textures: Cell<usize>,
    writes: Cell<u64>,
    views: RefCell<Vec<(usize, ViewDesc)>>,
}

struct RecordedBuffer {
    _memory: Option<Box<[u32]>>,
}

type Heap = RefCell<HashMap<usize, (usize, u32)>>;

impl DescriptorBackend for Recording {
    type Descriptor = (usize, u32);
    fn capture_descriptor(&self, heap: &Heap, index: usize) -> Self::Descriptor {
        heap.borrow().get(&index).copied().unwrap_or((0, 0))
    }
    fn write_descriptor(&self, heap: &Heap, index: usize, entry: &Self::Descriptor) {
        self.writes.set(self.writes.get() + 1);
        heap.borrow_mut().insert(index, *entry);
    }
}

impl ComputeBackend for Recording {
    type Queue = ();
    type Fence = Cell<u64>;
    type Buffer = RecordedBuffer;
    type Pipeline = ();
    type Heap = Heap;
    fn create_queue(&self) -> Result<(), String> {
        Ok(())
    }
    fn create_fence(&self, v: u64) -> Result<Self::Fence, String> {
        Ok(v.into())
    }
    fn wrap_title_memory(&self, _: *mut u8, _: usize) -> Result<RecordedBuffer, String> {
        Ok(RecordedBuffer { _memory: None })
    }
    fn wrap_title_span(
        &self,
        n: usize,
        _: &[(usize, *mut u8, usize)],
    ) -> Result<(RecordedBuffer, *mut u8), String> {
        self.host_buffer(n)
    }
    fn host_buffer(&self, len: usize) -> Result<(RecordedBuffer, *mut u8), String> {
        let mut memory = vec![0u32; len.div_ceil(4)].into_boxed_slice();
        let ptr = memory.as_mut_ptr().cast();
        Ok((RecordedBuffer { _memory: Some(memory) }, ptr))
    }
    fn gpu_address(&self, _: &RecordedBuffer, p: *const u8) -> u64 {
        p as u64
    }
    fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> {
        Ok(())
    }
    fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> {
        Ok(())
    }
    fn submit(&self, _: &(), _: &Submission<'_, Self>) -> Result<(), String> {
        Ok(())
    }
    fn signal(&self, f: &Self::Fence, v: u64) {
        f.set(v);
    }
    fn completed(&self, f: &Self::Fence) -> u64 {
        f.get()
    }
    fn wait(&self, f: &Self::Fence, v: u64, _: u64) -> bool {
        f.get() >= v
    }
}

impl ResourceBackend for Recording {
    type Texture = usize;
    type Sampler = SamplerDesc;
    fn create_heap(&self, _: HeapKind, _: usize) -> Result<Heap, String> {
        Ok(Heap::default())
    }
    fn heap_address(&self, h: &Heap, i: usize) -> u64 {
        h as *const Heap as u64 + i as u64 * 32
    }
    fn write_buffer(&self, h: &Heap, i: usize, _: &RecordedBuffer, p: *const u8, n: u32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (p as usize, n));
    }
    fn write_typed_buffer(
        &self,
        h: &Heap,
        i: usize,
        b: &RecordedBuffer,
        p: *const u8,
        n: u32,
        _: Format,
        _: bool,
    ) -> bool {
        self.write_buffer(h, i, b, p, n);
        true
    }
    fn write_texture(&self, h: &Heap, i: usize, t: &usize, _: f32) {
        self.writes.set(self.writes.get() + 1);
        let source = if *t & (1usize << 63) != 0 {
            self.views.borrow()[(*t & !(1usize << 63)) - 1].0
        } else {
            *t
        };
        h.borrow_mut().insert(i, (source, u32::MAX));
    }
    fn write_sampler(&self, h: &Heap, i: usize, _: &SamplerDesc, _: f32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (0, u32::MAX - 1));
    }
    fn clear_entry(&self, h: &Heap, i: usize) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (0, 0));
    }
    fn create_texture(&self, _: &TextureDesc) -> Result<usize, String> {
        self.textures.set(self.textures.get() + 1);
        Ok(self.textures.get())
    }
    fn create_texture_view(&self, t: &usize, view: &ViewDesc) -> Result<usize, String> {
        let mut views = self.views.borrow_mut();
        let key = (*t, *view);
        let index = views
            .iter()
            .position(|v| *v == key)
            .unwrap_or_else(|| {
                views.push(key);
                views.len() - 1
            });
        Ok((1usize << 63) | (index + 1))
    }
    fn create_texture_over_memory(
        &self,
        _: &RecordedBuffer,
        _: *const u8,
        desc: &TextureDesc,
        _: usize,
    ) -> Result<usize, String> {
        self.create_texture(desc)
    }
    fn linear_alignment(&self, _: Format) -> usize {
        256
    }
    fn upload_texture(&self, _: &usize, _: usize, _: usize, _: &[u8], _: usize, _: usize) {}
    fn read_texture(&self, _: &usize, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {}
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<SamplerDesc, String> {
        Ok(*desc)
    }
}

impl GraphicsBackend for Recording {
    type RenderPipeline = ();
    fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
        Ok(())
    }
    fn submit_passes(
        &self,
        _: &(),
        _: &PassSubmission<'_, Self>,
    ) -> Result<(), SubmitFailure> {
        Ok(())
    }
}

impl PresentBackend for Recording {
    type Surface = ();
    fn create_surface(&self, _: *mut std::ffi::c_void) -> Result<(), String> {
        Ok(())
    }
    fn present(&self, _: &(), _: &(), _: &[&usize]) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct HostBufferView {
    index: usize,
    addr: u64,
    size: u32,
}

#[derive(Clone, Debug)]
struct HostTable {
    heap_id: u32,
    /// Title heap base from the live capture (for dirty-page remapping).
    captured_start: u64,
    kind: HeapKind,
    count: usize,
    at: usize,
    end: usize,
    blob: String,
    marks: Vec<(usize, usize)>,
    buffers: Vec<HostBufferView>,
}

#[derive(Clone, Debug)]
struct HostCmd {
    tables: Vec<HostTable>,
    dirty_pages: Vec<usize>,
}

struct HeapMem {
    bytes: Box<[u8]>,
    heap: Rc<NativeHeap<Recording>>,
    captured_start: u64,
}

/// Run host-mirror replay over a capture directory. Prints counters + record hash.
pub fn run(dir: &Path) -> Result<(), String> {
    if std::env::var_os("VICTORY_TRACE_FRAME_TIME").is_none() {
        // SAFETY: CLI entry before other threads spawn.
        unsafe { std::env::set_var("VICTORY_TRACE_FRAME_TIME", "1") };
    }
    if std::env::var_os("VICTORY_PERSISTENT_DESC").is_none() {
        unsafe { std::env::set_var("VICTORY_PERSISTENT_DESC", "1") };
    }
    if std::env::var_os("VICTORY_CHANGE_PROPORTIONAL").is_none() {
        unsafe { std::env::set_var("VICTORY_CHANGE_PROPORTIONAL", "1") };
    }
    // Offline A/B of remirror cost needs every captured remirror to run; live table_clean
    // would mark the first complete and skip the rest (no pool/resource churn here).
    if std::env::var_os("VICTORY_TABLE_CLEAN").is_none() {
        unsafe { std::env::set_var("VICTORY_TABLE_CLEAN", "0") };
    }
    // Snapshot cache would skip set_title_view on repeated identical records.
    if std::env::var_os("VICTORY_MIRROR_CACHE").is_none() {
        unsafe { std::env::set_var("VICTORY_MIRROR_CACHE", "0") };
    }

    let host_path = dir.join("host.jsonl");
    if !host_path.is_file() {
        return Err(format!(
            "missing {}: capture with VICTORY_TRACE_HOST=1",
            host_path.display()
        ));
    }
    let cmds = load_host_cmds(&host_path)?;
    if cmds.is_empty() {
        return Err("host.jsonl has no remirror commands".into());
    }

    let mut blobs: HashMap<String, Vec<u8>> = HashMap::new();
    let res = dir.join("resources");
    for c in &cmds {
        for t in &c.tables {
            if t.blob.is_empty() || blobs.contains_key(&t.blob) {
                continue;
            }
            let path = res.join(&t.blob);
            let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            blobs.insert(t.blob.clone(), bytes);
        }
    }

    let host = NativeHost::new(Recording::default());
    let mut heaps: HashMap<u32, HeapMem> = HashMap::new();

    for c in &cmds {
        for t in &c.tables {
            if heaps.contains_key(&t.heap_id) {
                continue;
            }
            let step = step_of(t.kind);
            let len = t.count.saturating_mul(step).max(step);
            let mut bytes = vec![0u8; len].into_boxed_slice();
            let start = bytes.as_mut_ptr() as u64;
            let heap = host
                .heap(t.kind, start, t.count)
                .map_err(|e| format!("heap {}: {e}", t.heap_id))?;
            heap.records.set(Records::Owned);
            let pool = PoolInfo {
                id: t.heap_id as usize + 1,
                base: bytes.as_mut_ptr() as usize,
                len: bytes.len(),
                memory_entry: None,
            };
            host.memory().mapped(start as usize, bytes.len(), &pool, 0);
            heaps.insert(
                t.heap_id,
                HeapMem {
                    bytes,
                    heap,
                    captured_start: t.captured_start,
                },
            );
        }
    }

    let mut remirror_calls = 0u64;
    let mut hasher = blake3::Hasher::new();

    for c in &cmds {
        // Captured dirty bases are live title addresses; remap into this replay's heap mapping.
        // Empty → None so dirty_only_ok stays false (a Some([]) would mark persistent then visit
        // nothing on the next remirror).
        let dirty = remap_dirty(&c.dirty_pages, &heaps);
        change_proportional::set_replay_dirty((!dirty.is_empty()).then_some(dirty));
        let mut roots: Vec<Option<Root<Recording>>> = Vec::new();
        let mut table_entries: Vec<(u8, usize)> = Vec::new();
        for (slot, t) in c.tables.iter().enumerate() {
            let Some(hm) = heaps.get_mut(&t.heap_id) else {
                continue;
            };
            let step = step_of(t.kind);
            if let Some(blob) = blobs.get(&t.blob) {
                let off = t.at.saturating_mul(step);
                let n = ((t.end - t.at) * step).min(blob.len()).min(VIEW_CAP);
                if off + n <= hm.bytes.len() {
                    hm.bytes[off..off + n].copy_from_slice(&blob[..n]);
                }
            }
            // Re-register decoded buffer views into this process's VIEW_TAG table.
            for b in &t.buffers {
                let handle = hm.heap.start + (b.index * step) as u64;
                crate::descriptor::record(
                    handle,
                    crate::descriptor::View::Constant(b.addr, b.size),
                );
            }
            if !t.marks.is_empty() {
                super::store_sites::adopt(hm.heap.start, t.count, t.kind == HeapKind::Resource);
                for &(lo, hi) in &t.marks {
                    let addr = hm.heap.start + (lo * step) as u64;
                    let n = ((hi - lo) * step) as u64;
                    super::store_sites::note_store(addr, n);
                }
            }
            // Force a full remirror each command: pending_mirror / mirrored would otherwise
            // skip re-entry into set_title_view and hide the page-index tax.
            let count = hm.heap.count;
            *hm.heap.mirrored.borrow_mut() = super::entries::Entries::new(count, true);
            *hm.heap.pending_mirror.borrow_mut() = super::entries::Entries::new(count, true);
            *hm.heap.title_views.borrow_mut() = super::entries::Entries::new(count, true);
            while roots.len() <= slot {
                roots.push(None);
            }
            roots[slot] = Some(Root::Table(hm.heap.clone(), t.at));
            table_entries.push((slot as u8, t.end.saturating_sub(t.at).max(1)));
        }
        let binding = Binding {
            table_entries,
            name: Rc::from("host-replay"),
            ..Binding::default()
        };
        frame_time::count(Metric::MirrorBatches, 1);
        host.remirror_tables(&roots, Some(&binding));
        remirror_calls += 1;

        for t in &c.tables {
            let Some(hm) = heaps.get(&t.heap_id) else {
                continue;
            };
            let step = step_of(t.kind);
            let off = t.at.saturating_mul(step);
            let n = ((t.end - t.at) * step).min(hm.bytes.len().saturating_sub(off));
            hasher.update(&hm.bytes[off..off + n]);
            let mirrored = hm.heap.mirrored.borrow();
            for index in t.at..t.end {
                hasher.update(&[u8::from(mirrored.contains_key(&index))]);
            }
        }
    }
    change_proportional::set_replay_dirty(None);

    let remirror_ms = frame_time::value(Metric::Remirror) as f64 / 1e6;
    let remirrors = frame_time::value(Metric::Remirrors);
    let mirrors = frame_time::value(Metric::Mirrors);
    let mirror_batches = frame_time::value(Metric::MirrorBatches);
    let table_entries_skipped = frame_time::value(Metric::TableEntriesSkipped);
    let table_scan = frame_time::value(Metric::TableScan);
    let table_clean = frame_time::value(Metric::TableClean);
    let hash = hasher.finalize();

    println!(
        "host-replay: dir={} cmds={} remirror_calls={} remirror={:.3} remirrors={} mirrors={} mirror_batches={} table_entries_skipped={} table_scan={} table_clean={} mirrored_hash={}",
        dir.display(),
        cmds.len(),
        remirror_calls,
        remirror_ms,
        remirrors,
        mirrors,
        mirror_batches,
        table_entries_skipped,
        table_scan,
        table_clean,
        hash.to_hex()
    );
    let _ = PathBuf::from(dir);
    Ok(())
}

fn step_of(kind: HeapKind) -> usize {
    crate::descriptor::increment(u32::from(kind == HeapKind::Sampler)).unwrap_or(32) as usize
}

/// Map captured dirty page bases onto the replay heap's title addresses.
fn remap_dirty(pages: &[usize], heaps: &HashMap<u32, HeapMem>) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pages.len());
    for &page in pages {
        let p = page as u64;
        let mut mapped = false;
        for hm in heaps.values() {
            let cap = hm.captured_start;
            let len = hm.bytes.len() as u64;
            if p >= cap && p < cap + len {
                out.push((hm.heap.start + (p - cap)) as usize);
                mapped = true;
                break;
            }
        }
        if !mapped {
            // Keep unmapped bases so overflow / miss behaviour stays visible in counters.
            out.push(page);
        }
    }
    out
}

fn load_host_cmds(path: &Path) -> Result<Vec<HostCmd>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || !line.contains("\"kind\":\"remirror\"") {
            continue;
        }
        let dirty_pages = parse_hex_array(line, "dirty_pages").unwrap_or_default();
        let tables = parse_tables(line).unwrap_or_default();
        if tables.is_empty() {
            continue;
        }
        out.push(HostCmd {
            tables,
            dirty_pages,
        });
    }
    Ok(out)
}

fn parse_tables(line: &str) -> Option<Vec<HostTable>> {
    let start = line.find("\"tables\":[")?;
    let rest = &line[start + 10..];
    let end = find_matching_bracket(rest)?;
    let body = &rest[..end];
    let mut tables = Vec::new();
    for obj in split_objects(body) {
        let heap_id = json_u64(obj, "heap").unwrap_or(0) as u32;
        let captured_start = parse_hex_field(obj, "start").unwrap_or(0);
        let kind = match json_str(obj, "heap_kind").as_deref() {
            Some("sampler") => HeapKind::Sampler,
            _ => HeapKind::Resource,
        };
        let count = json_u64(obj, "count").unwrap_or(0) as usize;
        let at = json_u64(obj, "at").unwrap_or(0) as usize;
        let end_i = json_u64(obj, "end").unwrap_or(at as u64) as usize;
        let blob = json_str(obj, "blob").unwrap_or_default();
        let marks = parse_mark_pairs(obj).unwrap_or_default();
        let buffers = parse_buffers(obj).unwrap_or_default();
        tables.push(HostTable {
            heap_id,
            captured_start,
            kind,
            count,
            at,
            end: end_i,
            blob,
            marks,
            buffers,
        });
    }
    Some(tables)
}

fn parse_buffers(obj: &str) -> Option<Vec<HostBufferView>> {
    let start = obj.find("\"buffers\":[")?;
    let rest = &obj[start + 11..];
    let end = find_matching_bracket(rest)?;
    let body = &rest[..end];
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for part in split_objects(body) {
        let index = json_u64(part, "index").unwrap_or(0) as usize;
        let addr = parse_hex_field(part, "addr").unwrap_or(0);
        let size = json_u64(part, "size").unwrap_or(0) as u32;
        if addr != 0 && size != 0 {
            out.push(HostBufferView { index, addr, size });
        }
    }
    Some(out)
}

fn parse_mark_pairs(obj: &str) -> Option<Vec<(usize, usize)>> {
    let start = obj.find("\"marks\":[")?;
    let rest = &obj[start + 9..];
    let end = rest.find(']')?;
    let body = &rest[..end];
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for part in body.split("],[") {
        let p = part.trim_matches(|c| c == '[' || c == ']');
        let mut it = p.split(',');
        let a: usize = it.next()?.trim().parse().ok()?;
        let b: usize = it.next()?.trim().parse().ok()?;
        out.push((a, b));
    }
    Some(out)
}

fn parse_hex_field(obj: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":\"");
    let i = obj.find(&pat)? + pat.len();
    let rest = &obj[i..];
    let end = rest.find('"')?;
    let s = &rest[..end];
    let s = s.strip_prefix("0x").unwrap_or(s);
    u64::from_str_radix(s, 16).ok()
}

fn parse_hex_array(line: &str, key: &str) -> Option<Vec<usize>> {
    let pat = format!("\"{key}\":[");
    let i = line.find(&pat)? + pat.len();
    let rest = &line[i..];
    let end = rest.find(']')?;
    let body = &rest[..end];
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for part in body.split(',') {
        let s = part.trim().trim_matches('"');
        let s = s.strip_prefix("0x").unwrap_or(s);
        if s.is_empty() {
            continue;
        }
        out.push(usize::from_str_radix(s, 16).ok()?);
    }
    Some(out)
}

fn split_objects(body: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = None;
    for (i, c) in body.char_indices() {
        match c {
            '{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start {
                        out.push(&body[s..=i]);
                    }
                    start = None;
                }
            }
            _ => {}
        }
    }
    out
}

fn find_matching_bracket(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    None
}

fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let i = s.find(&pat)? + pat.len();
    let rest = &s[i..];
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

fn json_u64(s: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let rest = s[i..].trim_start();
    if rest.starts_with('"') {
        return None;
    }
    let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    n.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HOST_STRESS_DIR=<outside-repo> cargo test -p victory-gpu write_large_view_stress -- --ignored
    #[test]
    #[ignore = "writes a capture outside the repo when HOST_STRESS_DIR is set"]
    fn write_large_view_stress_capture() {
        let dir = PathBuf::from(std::env::var("HOST_STRESS_DIR").expect("HOST_STRESS_DIR"));
        fs::create_dir_all(dir.join("resources")).unwrap();
        const N: usize = 8;
        const LARGE: u32 = 174 << 20; // ~174 MiB, the #258 G-buffer class
        let records = vec![0u8; N * 32];
        let start = 0x7000_0000u64;
        let id = blake3::hash(&records);
        let hex = id.to_hex().to_string();
        fs::write(dir.join("resources").join(&hex), &records).unwrap();
        let buffers: String = (0..N)
            .map(|i| {
                let addr = 0x6000_0000u64 + (i as u64) * 0x0100_0000;
                format!("{{\"index\":{i},\"addr\":\"{addr:#x}\",\"size\":{LARGE}}}")
            })
            .collect::<Vec<_>>()
            .join(",");
        let line = format!(
            "{{\"frame\":1,\"seq\":0,\"kind\":\"remirror\",\"tables\":[{{\"heap\":1,\"start\":\"{start:#x}\",\"heap_kind\":\"resource\",\"count\":{N},\"at\":0,\"end\":{N},\"blob\":\"{hex}\",\"marks\":[],\"buffers\":[{buffers}]}}],\"dirty_pages\":[]}}\n"
        );
        let mut out = String::new();
        for seq in 0..64 {
            out.push_str(&line.replace("\"seq\":0", &format!("\"seq\":{seq}")));
        }
        fs::write(dir.join("host.jsonl"), out).unwrap();
        println!("wrote {} remirrors to {}", 64, dir.display());
    }
}
