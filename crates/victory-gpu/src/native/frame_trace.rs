//! `VICTORY_TRACE_FRAME` / `VICTORY_TRACE_RUN`: capture a present window's command stream,
//! consumed root-view bytes, dirty page ranges, pass counts, and frame_time timings — outside
//! the repo — so CPU / GPU / memory can be replayed offline without the game.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Cap for one root CBV dump (matches the offline `--cost` CBV footprint assumption).
const CBV_CAP: usize = 64 * 1024;
/// Cap for one root SRV/UAV dump (dirty/consumed subset; not whole textures).
const VIEW_CAP: usize = 256 * 1024;
/// Soft cap on unique blob bytes written for the whole run window.
const TRACE_BLOB_CAP: u64 = 4 << 30;
/// Cap coalesced dirty ranges recorded per frame (bounds on-disk size).
const DIRTY_RANGE_CAP: usize = 50_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    Cbv,
    Srv,
    Uav,
}

impl ViewKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ViewKind::Cbv => "cbv",
            ViewKind::Srv => "srv",
            ViewKind::Uav => "uav",
        }
    }

    pub fn cap(self) -> usize {
        match self {
            ViewKind::Cbv => CBV_CAP,
            ViewKind::Srv | ViewKind::Uav => VIEW_CAP,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RootViewBlob {
    pub title_va: u64,
    pub kind: ViewKind,
    pub bytes: Vec<u8>,
    /// GPU address the live `RootArgs` named for this view (for replay remapping).
    pub gpu_va: u64,
}

#[derive(Clone, Debug)]
pub struct DispatchRec {
    pub pipe: String,
    pub groups: [usize; 3],
    pub tpg: [usize; 3],
    pub root_args: Vec<u8>,
    pub views: Vec<RootViewBlob>,
    pub heap: bool,
    pub indirect: bool,
}

#[derive(Default, Debug, Clone)]
struct Counts {
    dispatches: u64,
    draws: u64,
    blits: u64,
    copies: u64,
    fills: u64,
    clears: u64,
    compute_passes: u64,
    render_passes: u64,
    blit_passes: u64,
    clear_passes: u64,
}

#[derive(Clone, Debug)]
struct Config {
    start: u64,
    count: u64,
    dir: PathBuf,
    dump_present: bool,
    /// When set (`VICTORY_RECORD_AT=w<n>`), the window is on `bench::world_frame()` not present index.
    world_at: Option<u64>,
}

/// One `NativeHost::execute` / `submit_passes` while the capture window is open.
#[derive(Clone, Debug, Default)]
pub struct SubmitRec {
    pub queue: u64,
    pub lists: u32,
    pub cmds: u32,
    pub passes: u32,
    /// Passes per committed command buffer (commit boundaries).
    pub pieces: Vec<u32>,
    /// Grouping cmds → passes (host enumeration).
    pub enum_ms: f64,
    /// Per-piece host prep attributed to this submit (encode-side stand-in on replay).
    pub piece_prep_ms: f64,
    /// `submit_passes` wall (encode + commit) for this execute.
    pub commit_ms: f64,
}

#[derive(Default, Debug)]
struct FrameAccum {
    cmds: Vec<CmdRec>,
    counts: Counts,
    bytes_referenced: u64,
    /// Coalesced dirty title-page ranges `(base, len_bytes)` at present.
    dirty_ranges: Vec<(u64, u64)>,
    /// Follow looks this frame: unique view ranges + union of PoolTable dirty.
    follow_views: Option<Vec<(u64, u64, u32)>>,
    follow_dirty: Vec<(u64, u64)>,
    follow_dirty_full: bool,
    follow_looks: u64,
    /// Texture sync job sizes (bytes) observed under prepare this frame.
    sync_sizes: Vec<u64>,
    /// Submits recorded this frame (`note_submit`).
    submits: Vec<SubmitRec>,
}

struct Trace {
    cfg: Config,
    /// Open frame being recorded (`presented()+1` while capturing).
    open: Option<FrameAccum>,
    open_frame: u64,
    /// Unique resource blobs across the whole run: id → bytes.
    blobs: HashMap<[u8; 32], Vec<u8>>,
    bytes_referenced: u64,
    bytes_dumped: u64,
    frames_flushed: u64,
    total_counts: Counts,
    /// Whether the run-level files have been opened.
    files_ready: bool,
    finished: bool,
}

#[derive(Clone, Debug)]
enum CmdRec {
    Dispatch(DispatchRec),
    Draw { pipe: String },
    Blit { kind: &'static str },
    Clear,
    Pass { kind: &'static str },
}

static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
static STATE: Mutex<Option<Trace>> = Mutex::new(None);
static DONE: AtomicBool = AtomicBool::new(false);

fn config() -> Option<&'static Config> {
    CONFIG
        .get_or_init(|| {
            // Prefer the run window; then single-frame; then VICTORY_RECORD (sibling semantics).
            if let Some(c) = parse_run_env() {
                return Some(c);
            }
            if let Some(c) = parse_frame_env() {
                return Some(c);
            }
            parse_record_env()
        })
        .as_ref()
}

fn parse_run_env() -> Option<Config> {
    let raw = std::env::var("VICTORY_TRACE_RUN").ok()?;
    let parts: Vec<&str> = raw.splitn(3, ',').collect();
    if parts.len() < 2 {
        return None;
    }
    let start: u64 = parts[0].trim().parse().ok()?;
    let count: u64 = parts[1].trim().parse().ok()?;
    if start == 0 || count == 0 {
        return None;
    }
    let dir = if parts.len() == 3 && !parts[2].trim().is_empty() {
        PathBuf::from(parts[2].trim())
    } else {
        std::env::temp_dir()
            .join("victory-run-traces")
            .join(format!("run-{start}-{count}"))
    };
    let dump_present = std::env::var_os("VICTORY_TRACE_RUN_PRESENT")
        .is_some_and(|v| v != "0");
    Some(Config {
        start,
        count,
        dir,
        dump_present,
        world_at: None,
    })
}

fn parse_frame_env() -> Option<Config> {
    let raw = std::env::var("VICTORY_TRACE_FRAME").ok()?;
    let (n, dir) = match raw.split_once(',') {
        Some((n, dir)) => (n, PathBuf::from(dir)),
        None => {
            let base = std::env::temp_dir().join("victory-frame-traces");
            (raw.as_str(), base.join(format!("frame-{}", raw.trim())))
        }
    };
    let target: u64 = n.trim().parse().ok()?;
    if target == 0 {
        return None;
    }
    Some(Config {
        start: target,
        count: 1,
        dir,
        dump_present: std::env::var_os("VICTORY_TRACE_RUN_PRESENT")
            .is_some_and(|v| v != "0"),
        world_at: None,
    })
}

/// Sibling-style one-frame record: `VICTORY_RECORD=<dir>` + optional `VICTORY_RECORD_AT`.
/// `w<n>` uses `bench::world_frame()`; `f<n>` / bare uses present index. Writes `<dir>/capture-0`.
fn parse_record_env() -> Option<Config> {
    let folder = std::env::var("VICTORY_RECORD").ok()?;
    if folder.is_empty() {
        return None;
    }
    let frames = std::env::var("VICTORY_RECORD_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1u64)
        .max(1);
    let at = std::env::var("VICTORY_RECORD_AT").unwrap_or_default();
    let (start, world_at) = if let Some(rest) = at.strip_prefix('w').or_else(|| at.strip_prefix('W')) {
        let n: u64 = rest.trim().parse().ok()?;
        if n == 0 {
            return None;
        }
        (n, Some(n))
    } else if let Some(rest) = at.strip_prefix('f').or_else(|| at.strip_prefix('F')) {
        (rest.trim().parse().ok()?, None)
    } else if at.trim().is_empty() {
        (1, None)
    } else {
        (at.trim().parse().ok()?, None)
    };
    if start == 0 {
        return None;
    }
    let dir = PathBuf::from(folder).join("capture-0");
    Some(Config {
        start,
        count: frames,
        dir,
        dump_present: true,
        world_at,
    })
}

fn in_window(cfg: &Config, present: u64) -> bool {
    if let Some(w0) = cfg.world_at {
        let wf = crate::bench::world_frame();
        wf >= w0 && wf < w0.saturating_add(cfg.count)
    } else {
        present >= cfg.start && present < cfg.start.saturating_add(cfg.count)
    }
}

/// Whether any capture switch is set.
pub fn configured() -> bool {
    config().is_some()
}

/// True while the host is recording a frame inside the capture window.
pub fn capturing() -> bool {
    let Some(cfg) = config() else {
        return false;
    };
    if DONE.load(Ordering::Relaxed) {
        return false;
    }
    let next = crate::queue::presented() + 1;
    in_window(cfg, next)
}

/// Whether the capture wants a presented-frame pixel dump at the end of each traced present.
pub fn dump_present() -> bool {
    config().is_some_and(|c| c.dump_present)
}

fn with_trace<R>(f: impl FnOnce(&mut Trace) -> R) -> Option<R> {
    let cfg = config()?.clone();
    if DONE.load(Ordering::Relaxed) {
        return None;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(Trace {
            cfg,
            open: None,
            open_frame: 0,
            blobs: HashMap::new(),
            bytes_referenced: 0,
            bytes_dumped: 0,
            frames_flushed: 0,
            total_counts: Counts::default(),
            files_ready: false,
            finished: false,
        });
    }
    guard.as_mut().map(f)
}

fn ensure_open(t: &mut Trace, frame: u64) {
    if t.open.is_some() && t.open_frame == frame {
        return;
    }
    t.open = Some(FrameAccum::default());
    t.open_frame = frame;
}

/// Stable content id for dedup inside one trace (not a cryptographic hash).
fn blob_id(bytes: &[u8]) -> [u8; 32] {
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
    out
}

fn hex32(id: &[u8; 32]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// Dump up to `cap` mapped bytes at a title VA. Returns empty when unmapped.
pub fn dump_title_bytes(
    memory: &super::memory::PoolTable,
    addr: u64,
    cap: usize,
) -> Vec<u8> {
    if cap == 0 {
        return Vec::new();
    }
    let want = match memory.resolve_prefix(addr, cap as u64) {
        Some(super::memory::ResolvedPrefix::Linear(_, _)) => cap,
        Some(super::memory::ResolvedPrefix::Scattered(n)) => (n as usize).min(cap),
        None => return Vec::new(),
    };
    if want == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; want];
    let ok = memory.read_mapped_with(addr as usize, &mut out, |at, dst| {
        crate::native::safe_read(at as *const u8, dst)
    });
    match ok {
        Some(true) => out,
        Some(false) => out,
        None => Vec::new(),
    }
}

fn ingest_view_bytes(t: &mut Trace, bytes_referenced: &mut u64, views: &[RootViewBlob]) {
    for v in views {
        *bytes_referenced += v.bytes.len() as u64;
        t.bytes_referenced += v.bytes.len() as u64;
        if v.bytes.is_empty() || t.bytes_dumped >= TRACE_BLOB_CAP {
            continue;
        }
        let id = blob_id(&v.bytes);
        t.blobs.entry(id).or_insert_with(|| {
            t.bytes_dumped += v.bytes.len() as u64;
            v.bytes.clone()
        });
    }
}

/// Record one prepared compute dispatch (call only when [`capturing`]).
pub fn record_dispatch(rec: DispatchRec) {
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        let mut ref_bytes = 0u64;
        ingest_view_bytes(t, &mut ref_bytes, &rec.views);
        let acc = t.open.as_mut().unwrap();
        acc.bytes_referenced += ref_bytes;
        acc.counts.dispatches += 1;
        acc.cmds.push(CmdRec::Dispatch(rec));
    });
}

pub fn record_draw(pipe: &str) {
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        let acc = t.open.as_mut().unwrap();
        acc.counts.draws += 1;
        acc.cmds.push(CmdRec::Draw {
            pipe: pipe.to_owned(),
        });
    });
}

pub fn record_blit(kind: &'static str) {
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        let acc = t.open.as_mut().unwrap();
        match kind {
            "fill" => acc.counts.fills += 1,
            "copy" => acc.counts.copies += 1,
            _ => acc.counts.blits += 1,
        }
        acc.cmds.push(CmdRec::Blit { kind });
    });
}

pub fn record_clear() {
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        let acc = t.open.as_mut().unwrap();
        acc.counts.clears += 1;
        acc.cmds.push(CmdRec::Clear);
    });
}

pub fn note_pass_kind(kind: &str) {
    let kind: &'static str = match kind {
        "compute" => "compute",
        "render" => "render",
        "blit" => "blit",
        "clear" => "clear",
        "mesh" => "mesh",
        _ => return,
    };
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        let acc = t.open.as_mut().unwrap();
        match kind {
            "compute" => acc.counts.compute_passes += 1,
            "render" => acc.counts.render_passes += 1,
            "blit" => acc.counts.blit_passes += 1,
            "clear" => acc.counts.clear_passes += 1,
            _ => {}
        }
        acc.cmds.push(CmdRec::Pass { kind });
    });
}

/// Passes per command buffer from `VICTORY_PASSES_PER_BUFFER` (0 = whole submit in one CB).
pub fn passes_per_buffer() -> usize {
    std::env::var("VICTORY_PASSES_PER_BUFFER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

/// Split `n_passes` into piece sizes the Metal submit path would commit.
pub fn piece_pass_counts(n_passes: usize, per: usize) -> Vec<u32> {
    if n_passes == 0 {
        return Vec::new();
    }
    if per == 0 || n_passes <= per {
        return vec![n_passes as u32];
    }
    let mut out = Vec::with_capacity(n_passes.div_ceil(per));
    let mut left = n_passes;
    while left > 0 {
        let n = left.min(per);
        out.push(n as u32);
        left -= n;
    }
    out
}

/// Record one execute's submission structure + host times (enumeration / piece prep / commit).
pub fn note_submit(rec: SubmitRec) {
    let _ = with_trace(|t| {
        let frame = crate::queue::presented() + 1;
        ensure_open(t, frame);
        t.open.as_mut().unwrap().submits.push(rec);
    });
}

/// Coalesce sorted page bases into `(base, len_bytes)` ranges; cap count.
fn coalesce_dirty(pages: &[usize], page: usize) -> Vec<(u64, u64)> {
    if pages.is_empty() || page == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = pages[0] as u64;
    let mut end = start + page as u64;
    for &p in &pages[1..] {
        let p = p as u64;
        if p == end {
            end += page as u64;
        } else {
            ranges.push((start, end - start));
            if ranges.len() >= DIRTY_RANGE_CAP {
                return ranges;
            }
            start = p;
            end = p + page as u64;
        }
    }
    if ranges.len() < DIRTY_RANGE_CAP {
        ranges.push((start, end - start));
    }
    ranges
}

/// Snapshot dirty title pages into the open frame (call after PresentX bumps `presented`).
/// Prefers PoolTable dirty accumulated via [`note_follow`]; falls back to change-proportional pages.
pub fn snapshot_dirty(frame: u64) {
    let _ = with_trace(|t| {
        if !in_window(&t.cfg, frame) {
            return;
        }
        ensure_open(t, frame);
        let acc = t.open.as_mut().unwrap();
        if !acc.follow_dirty.is_empty() || acc.follow_dirty_full {
            acc.dirty_ranges = if acc.follow_dirty_full {
                vec![(0, u64::MAX)]
            } else {
                coalesce_len_ranges(&acc.follow_dirty)
            };
            return;
        }
        let pages = super::change_proportional::sorted_dirty_pages();
        let page = victory_platform::mem::page_size().max(4096);
        acc.dirty_ranges = coalesce_dirty(&pages, page);
    });
}

/// Record one `follow_title_pages` look: view census (once per frame) + dirty ranges.
pub fn note_follow(dirty: &super::memory::DirtyRanges, views: impl FnOnce() -> Vec<(u64, u64, u32)>) {
    let _ = with_trace(|t| {
        let Some(acc) = t.open.as_mut() else {
            return;
        };
        acc.follow_looks += 1;
        if acc.follow_views.is_none() {
            acc.follow_views = Some(views());
        }
        match dirty {
            super::memory::DirtyRanges::Full => acc.follow_dirty_full = true,
            super::memory::DirtyRanges::Ranges(r) => {
                for &(a, e) in r {
                    if e > a {
                        acc.follow_dirty.push((a as u64, (e - a) as u64));
                    }
                }
            }
        }
    });
}

/// Record texture-sync job sizes prepared this frame (no texel bytes).
pub fn note_sync_sizes(sizes: &[u64]) {
    let _ = with_trace(|t| {
        let Some(acc) = t.open.as_mut() else {
            return;
        };
        acc.sync_sizes.extend_from_slice(sizes);
    });
}

fn coalesce_len_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut v: Vec<(u64, u64)> = ranges.to_vec();
    v.sort_by_key(|&(b, _)| b);
    let mut out = Vec::new();
    let (mut start, mut len) = v[0];
    for &(b, l) in &v[1..] {
        if b <= start.saturating_add(len) {
            let end = start.saturating_add(len).max(b.saturating_add(l));
            len = end.saturating_sub(start);
        } else {
            out.push((start, len));
            if out.len() >= DIRTY_RANGE_CAP {
                return out;
            }
            start = b;
            len = l;
        }
    }
    if out.len() < DIRTY_RANGE_CAP {
        out.push((start, len));
    }
    out
}


/// Store a presented-frame pixel dump for offline pixel-identical checks.
pub fn record_present_pixels(frame: u64, width: usize, height: usize, bgra: &[u8]) {
    let _ = with_trace(|t| {
        if !t.cfg.dump_present {
            return;
        }
        if !in_window(&t.cfg, frame) {
            return;
        }
        if let Err(e) = write_present_dump(&t.cfg.dir, frame, width, height, bgra) {
            tracing::warn!(error = %e, frame, "run trace present dump not written");
        }
    });
}

fn write_present_dump(
    dir: &Path,
    frame: u64,
    width: usize,
    height: usize,
    bgra: &[u8],
) -> std::io::Result<()> {
    let pdir = dir.join("presents");
    fs::create_dir_all(&pdir)?;
    fs::write(pdir.join(format!("{frame}.bgra")), bgra)?;
    let mut meta = fs::File::create(pdir.join(format!("{frame}.json")))?;
    writeln!(
        meta,
        "{{\"frame\":{frame},\"width\":{width},\"height\":{height},\"bytes\":{},\"hash\":\"{}\"}}",
        bgra.len(),
        hex32(&blob_id(bgra))
    )?;
    Ok(())
}

/// Present index `frame` just completed. Flush that frame when it falls in the window.
pub fn on_present(frame: u64, timings: &Timings) {
    let Some(cfg) = config() else {
        return;
    };
    if DONE.load(Ordering::Relaxed) {
        return;
    }
    if !in_window(cfg, frame) {
        return;
    }
    let _ = with_trace(|t| flush_frame(t, frame, timings));
    let done = if let Some(w0) = cfg.world_at {
        crate::bench::world_frame() + 1 >= w0.saturating_add(cfg.count)
    } else {
        frame + 1 >= cfg.start.saturating_add(cfg.count)
    };
    if done {
        let _ = with_trace(finish_run);
        DONE.store(true, Ordering::Relaxed);
    }
}

/// Frame-time fields the replay uses as reference (ms and counts).
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub wall_ms: f64,
    pub execute_ms: f64,
    pub gpu_ms: f64,
    /// TITLE hold time (`lock_held`) — host work the CPU replay targets.
    pub host_ms: f64,
    pub lock_held_ms: f64,
    pub lock_wait_ms: f64,
    pub lock_takes: u64,
    pub lock_max_hold_ms: f64,
    pub guest_ms: f64,
    pub guest_host_ms: f64,
    pub mirror_ms: f64,
    pub prep_ms: f64,
    pub follow_ms: f64,
    pub sync_prepare_ms: f64,
    pub hold_sync_ms: f64,
    pub hold_submit_ms: f64,
    pub backend_ms: f64,
    pub cmds: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub passes_compute: u64,
    pub passes_render: u64,
    pub passes_blit: u64,
    pub passes_clear: u64,
    /// Command buffers committed this frame (`cbs` in frame time).
    pub cbs: u64,
    /// `ExecuteCommandLists` / host executes this frame (`submits` in frame time).
    pub submits: u64,
}

fn ensure_files(t: &mut Trace) -> std::io::Result<()> {
    if t.files_ready {
        return Ok(());
    }
    fs::create_dir_all(&t.cfg.dir)?;
    fs::create_dir_all(t.cfg.dir.join("resources"))?;
    // Truncate run-level streams for a fresh capture.
    fs::File::create(t.cfg.dir.join("commands.jsonl"))?;
    fs::File::create(t.cfg.dir.join("frames.jsonl"))?;
    fs::File::create(t.cfg.dir.join("dirty.jsonl"))?;
    fs::File::create(t.cfg.dir.join("host.jsonl"))?;
    t.files_ready = true;
    Ok(())
}

fn flush_frame(t: &mut Trace, frame: u64, timings: &Timings) {
    if t.finished {
        return;
    }
    if let Err(e) = ensure_files(t) {
        tracing::warn!(error = %e, "run trace dir not created");
        return;
    }
    let acc = t
        .open
        .take()
        .filter(|_| t.open_frame == frame)
        .unwrap_or_default();
    if let Err(e) = append_frame(t, frame, &acc, timings) {
        tracing::warn!(error = %e, frame, "run trace frame not written");
        return;
    }
    t.total_counts.dispatches += acc.counts.dispatches;
    t.total_counts.draws += acc.counts.draws;
    t.total_counts.blits += acc.counts.blits;
    t.total_counts.copies += acc.counts.copies;
    t.total_counts.fills += acc.counts.fills;
    t.total_counts.clears += acc.counts.clears;
    t.total_counts.compute_passes += acc.counts.compute_passes;
    t.total_counts.render_passes += acc.counts.render_passes;
    t.total_counts.blit_passes += acc.counts.blit_passes;
    t.total_counts.clear_passes += acc.counts.clear_passes;
    t.frames_flushed += 1;
    tracing::warn!(
        frame,
        dir = %t.cfg.dir.display(),
        dispatches = acc.counts.dispatches,
        draws = acc.counts.draws,
        cmds = acc.cmds.len(),
        dirty_ranges = acc.dirty_ranges.len(),
        wall_ms = timings.wall_ms,
        host_ms = timings.host_ms,
        gpu_ms = timings.gpu_ms,
        "run trace frame written"
    );
}

fn append_frame(
    t: &Trace,
    frame: u64,
    acc: &FrameAccum,
    timings: &Timings,
) -> std::io::Result<()> {
    let res_dir = t.cfg.dir.join("resources");
    for (id, bytes) in &t.blobs {
        let path = res_dir.join(hex32(id));
        if !path.exists() {
            fs::write(path, bytes)?;
        }
    }

    let mut cmds = fs::OpenOptions::new()
        .append(true)
        .open(t.cfg.dir.join("commands.jsonl"))?;
    for (i, c) in acc.cmds.iter().enumerate() {
        match c {
            CmdRec::Dispatch(d) => {
                let views: Vec<String> = d
                    .views
                    .iter()
                    .map(|v| {
                        let id = if v.bytes.is_empty() {
                            String::new()
                        } else {
                            hex32(&blob_id(&v.bytes))
                        };
                        format!(
                            "{{\"va\":\"{:#x}\",\"kind\":\"{}\",\"len\":{},\"gpu\":\"{:#x}\",\"blob\":\"{id}\"}}",
                            v.title_va,
                            v.kind.as_str(),
                            v.bytes.len(),
                            v.gpu_va
                        )
                    })
                    .collect();
                writeln!(
                    cmds,
                    "{{\"frame\":{frame},\"i\":{i},\"kind\":\"dispatch\",\"pipe\":{},\"groups\":[{},{},{}],\"tpg\":[{},{},{}],\"heap\":{},\"indirect\":{},\"root_args_hex\":{},\"views\":[{}]}}",
                    json_str(&d.pipe),
                    d.groups[0],
                    d.groups[1],
                    d.groups[2],
                    d.tpg[0],
                    d.tpg[1],
                    d.tpg[2],
                    d.heap,
                    d.indirect,
                    json_str(&hex_bytes(&d.root_args)),
                    views.join(",")
                )?;
            }
            CmdRec::Draw { pipe } => {
                writeln!(
                    cmds,
                    "{{\"frame\":{frame},\"i\":{i},\"kind\":\"draw\",\"pipe\":{}}}",
                    json_str(pipe)
                )?;
            }
            CmdRec::Blit { kind } => {
                writeln!(
                    cmds,
                    "{{\"frame\":{frame},\"i\":{i},\"kind\":\"blit\",\"blit\":\"{kind}\"}}"
                )?;
            }
            CmdRec::Clear => {
                writeln!(
                    cmds,
                    "{{\"frame\":{frame},\"i\":{i},\"kind\":\"clear\"}}"
                )?;
            }
            CmdRec::Pass { kind } => {
                writeln!(
                    cmds,
                    "{{\"frame\":{frame},\"i\":{i},\"kind\":\"pass\",\"pass\":\"{kind}\"}}"
                )?;
            }
        }
    }

    let mut dirty = fs::OpenOptions::new()
        .append(true)
        .open(t.cfg.dir.join("dirty.jsonl"))?;
    let ranges: Vec<String> = acc
        .dirty_ranges
        .iter()
        .map(|(b, l)| format!("{{\"base\":\"{b:#x}\",\"len\":{l}}}"))
        .collect();
    writeln!(
        dirty,
        "{{\"frame\":{frame},\"ranges\":[{}],\"range_count\":{},\"bytes\":{}}}",
        ranges.join(","),
        acc.dirty_ranges.len(),
        acc.dirty_ranges.iter().map(|(_, l)| *l).sum::<u64>()
    )?;

    let dumped_frame: u64 = {
        // Approximate: unique blobs referenced this frame that exist in the shared set.
        let mut n = 0u64;
        for c in &acc.cmds {
            if let CmdRec::Dispatch(d) = c {
                for v in &d.views {
                    if !v.bytes.is_empty() {
                        n += v.bytes.len() as u64;
                    }
                }
            }
        }
        n
    };
    let fraction = if acc.bytes_referenced == 0 {
        0.0
    } else {
        // Cap-aware: bytes that made it into the shared blob set this frame vs referenced.
        let kept = dumped_frame.min(acc.bytes_referenced);
        kept as f64 / acc.bytes_referenced as f64
    };

    let mut frames = fs::OpenOptions::new()
        .append(true)
        .open(t.cfg.dir.join("frames.jsonl"))?;
    writeln!(
        frames,
        "{{\"frame\":{frame},\"commands\":{},\"dispatches\":{},\"draws\":{},\"blits\":{},\"copies\":{},\"fills\":{},\"clears\":{},\"passes_compute\":{},\"passes_render\":{},\"passes_blit\":{},\"passes_clear\":{},\"bytes_referenced\":{},\"dump_fraction\":{fraction:.6},\"dirty_ranges\":{},\"timings\":{}}}",
        acc.cmds.len(),
        acc.counts.dispatches,
        acc.counts.draws,
        acc.counts.blits + acc.counts.copies + acc.counts.fills,
        acc.counts.copies,
        acc.counts.fills,
        acc.counts.clears,
        acc.counts.compute_passes,
        acc.counts.render_passes,
        acc.counts.blit_passes,
        acc.counts.clear_passes,
        acc.bytes_referenced,
        acc.dirty_ranges.len(),
        timings_json(timings)
    )?;

    let mut host = fs::OpenOptions::new()
        .append(true)
        .open(t.cfg.dir.join("host.jsonl"))?;
    let views = acc.follow_views.as_deref().unwrap_or(&[]);
    let view_entries: u64 = views.iter().map(|(_, _, n)| u64::from(*n)).sum();
    let view_json: Vec<String> = views
        .iter()
        .map(|(a, l, n)| format!("{{\"addr\":\"{a:#x}\",\"len\":{l},\"n\":{n}}}"))
        .collect();
    let dirty_json: Vec<String> = acc
        .follow_dirty
        .iter()
        .map(|(b, l)| format!("{{\"base\":\"{b:#x}\",\"len\":{l}}}"))
        .collect();
    let sync_json: Vec<String> = acc.sync_sizes.iter().map(|s| s.to_string()).collect();
    let cb_count: u64 = acc
        .submits
        .iter()
        .map(|s| s.pieces.len() as u64)
        .sum();
    let submits_n = acc.submits.len() as u64;
    // Prefer live cbs/submits from frame time when present; else census from recorded pieces.
    let cbs = if timings.cbs > 0 {
        timings.cbs
    } else {
        cb_count
    };
    let submits_out = if timings.submits > 0 {
        timings.submits
    } else {
        submits_n
    };
    for (seq, s) in acc.submits.iter().enumerate() {
        let pieces: Vec<String> = s.pieces.iter().map(|n| n.to_string()).collect();
        let submit_ms = s.enum_ms + s.piece_prep_ms + s.commit_ms;
        writeln!(
            host,
            "{{\"frame\":{frame},\"kind\":\"submit\",\"seq\":{seq},\"queue\":\"{:#x}\",\"lists\":{},\"cmds\":{},\"passes\":{},\"pieces\":[{}],\"enum_ms\":{},\"piece_prep_ms\":{},\"commit_ms\":{},\"submit_ms\":{}}}",
            s.queue,
            s.lists,
            s.cmds,
            s.passes,
            pieces.join(","),
            s.enum_ms,
            s.piece_prep_ms,
            s.commit_ms,
            submit_ms
        )?;
    }
    writeln!(
        host,
        "{{\"frame\":{frame},\"kind\":\"census\",\"dirty_full\":{},\"dirty\":[{}],\"views\":[{}],\"view_entries\":{view_entries},\"sync_sizes\":[{}],\"follow_looks\":{},\"follow_ms\":{},\"prep_ms\":{},\"sync_ms\":{},\"mirror_ms\":{},\"hold_submit_ms\":{},\"backend_ms\":{},\"execute_ms\":{},\"host_ms\":{},\"lock_held_ms\":{},\"submits\":{submits_out},\"cb_count\":{cbs}}}",
        acc.follow_dirty_full,
        dirty_json.join(","),
        view_json.join(","),
        sync_json.join(","),
        acc.follow_looks,
        timings.follow_ms,
        timings.prep_ms,
        timings.sync_prepare_ms,
        timings.mirror_ms,
        timings.hold_submit_ms,
        timings.backend_ms,
        timings.execute_ms,
        timings.host_ms,
        timings.lock_held_ms
    )?;
    Ok(())
}

fn timings_json(t: &Timings) -> String {
    format!(
        "{{\"wall_ms\":{},\"execute_ms\":{},\"gpu_ms\":{},\"host_ms\":{},\"lock_held_ms\":{},\"lock_wait_ms\":{},\"lock_takes\":{},\"lock_max_hold_ms\":{},\"guest_ms\":{},\"guest_host_ms\":{},\"mirror_ms\":{},\"prep_ms\":{},\"follow_ms\":{},\"sync_prepare_ms\":{},\"hold_sync_ms\":{},\"hold_submit_ms\":{},\"backend_ms\":{},\"cmds\":{},\"draws\":{},\"dispatches\":{},\"passes_compute\":{},\"passes_render\":{},\"passes_blit\":{},\"passes_clear\":{},\"cbs\":{},\"submits\":{}}}",
        t.wall_ms,
        t.execute_ms,
        t.gpu_ms,
        t.host_ms,
        t.lock_held_ms,
        t.lock_wait_ms,
        t.lock_takes,
        t.lock_max_hold_ms,
        t.guest_ms,
        t.guest_host_ms,
        t.mirror_ms,
        t.prep_ms,
        t.follow_ms,
        t.sync_prepare_ms,
        t.hold_sync_ms,
        t.hold_submit_ms,
        t.backend_ms,
        t.cmds,
        t.draws,
        t.dispatches,
        t.passes_compute,
        t.passes_render,
        t.passes_blit,
        t.passes_clear,
        t.cbs,
        t.submits
    )
}

fn finish_run(t: &mut Trace) {
    if t.finished {
        return;
    }
    t.finished = true;
    if let Err(e) = write_manifest(t) {
        tracing::warn!(error = %e, dir = %t.cfg.dir.display(), "run trace manifest not written");
        return;
    }
    let fraction = if t.bytes_referenced == 0 {
        0.0
    } else {
        t.bytes_dumped as f64 / t.bytes_referenced as f64
    };
    tracing::warn!(
        start = t.cfg.start,
        count = t.cfg.count,
        frames = t.frames_flushed,
        dir = %t.cfg.dir.display(),
        dispatches = t.total_counts.dispatches,
        draws = t.total_counts.draws,
        blobs = t.blobs.len(),
        bytes_referenced = t.bytes_referenced,
        bytes_dumped = t.bytes_dumped,
        dump_fraction = format!("{fraction:.3}"),
        "run trace written"
    );
}

fn write_manifest(t: &Trace) -> std::io::Result<()> {
    let fraction = if t.bytes_referenced == 0 {
        0.0
    } else {
        t.bytes_dumped as f64 / t.bytes_referenced as f64
    };
    let mut man = fs::File::create(t.cfg.dir.join("manifest.json"))?;
    writeln!(man, "{{")?;
    writeln!(man, "  \"version\": 2,")?;
    writeln!(man, "  \"start\": {},", t.cfg.start)?;
    writeln!(man, "  \"count\": {},", t.cfg.count)?;
    writeln!(man, "  \"frames\": {},", t.frames_flushed)?;
    // Single-frame compat field for older --replay paths.
    if t.cfg.count == 1 {
        writeln!(man, "  \"frame\": {},", t.cfg.start)?;
    }
    writeln!(man, "  \"dispatches\": {},", t.total_counts.dispatches)?;
    writeln!(man, "  \"draws\": {},", t.total_counts.draws)?;
    writeln!(
        man,
        "  \"blits\": {},",
        t.total_counts.blits + t.total_counts.copies + t.total_counts.fills
    )?;
    writeln!(man, "  \"copies\": {},", t.total_counts.copies)?;
    writeln!(man, "  \"fills\": {},", t.total_counts.fills)?;
    writeln!(man, "  \"clears\": {},", t.total_counts.clears)?;
    writeln!(
        man,
        "  \"passes_compute\": {},",
        t.total_counts.compute_passes
    )?;
    writeln!(
        man,
        "  \"passes_render\": {},",
        t.total_counts.render_passes
    )?;
    writeln!(man, "  \"passes_blit\": {},", t.total_counts.blit_passes)?;
    writeln!(man, "  \"passes_clear\": {},", t.total_counts.clear_passes)?;
    writeln!(man, "  \"bytes_referenced\": {},", t.bytes_referenced)?;
    writeln!(man, "  \"bytes_dumped\": {},", t.bytes_dumped)?;
    writeln!(man, "  \"blob_count\": {},", t.blobs.len())?;
    writeln!(man, "  \"dump_fraction\": {fraction:.6},")?;
    writeln!(
        man,
        "  \"substrates\": [\"cpu\",\"gpu\",\"memory\"],"
    )?;
    writeln!(
        man,
        "  \"note\": \"windowed run: cmds+passes (CPU/GPU), consumed root-view blobs + dirty page ranges (memory); textures/bindless heap not fully dumped; present dumps optional via VICTORY_TRACE_RUN_PRESENT\""
    )?;
    writeln!(man, "}}")?;
    let _ = Path::new(&t.cfg.dir);
    Ok(())
}

fn hex_bytes(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Parse a written `commands.jsonl` dispatch line's essential fields (tests + replay).
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedDispatch {
    pub frame: Option<u64>,
    pub pipe: String,
    pub groups: [usize; 3],
    pub tpg: [usize; 3],
    pub heap: bool,
    pub indirect: bool,
    pub root_args: Vec<u8>,
    pub views: Vec<(u64, ViewKind, u64, String, usize)>,
}

/// Minimal JSONL field scrape (no serde). Enough for our writer + tests.
pub fn parse_dispatch_line(line: &str) -> Option<ParsedDispatch> {
    if !line.contains("\"kind\":\"dispatch\"") {
        return None;
    }
    let frame = json_u64_field(line, "frame");
    let pipe = json_string_field(line, "pipe")?;
    let groups = json_usize3_field(line, "groups")?;
    let tpg = json_usize3_field(line, "tpg")?;
    let heap = line.contains("\"heap\":true");
    let indirect = line.contains("\"indirect\":true");
    let root_hex = json_string_field(line, "root_args_hex")?;
    let root_args = hex_decode(&root_hex)?;
    let mut views = Vec::new();
    if let Some(start) = line.find("\"views\":[") {
        let rest = &line[start + 9..];
        let end = rest.find(']')?;
        let body = &rest[..end];
        for obj in body.split("},{").filter(|s| !s.is_empty()) {
            let o = obj.trim_start_matches('{').trim_end_matches('}');
            let va = json_hex_field(o, "va").unwrap_or(0);
            let kind = match json_string_field(o, "kind").as_deref() {
                Some("cbv") => ViewKind::Cbv,
                Some("uav") => ViewKind::Uav,
                _ => ViewKind::Srv,
            };
            let gpu = json_hex_field(o, "gpu").unwrap_or(0);
            let blob = json_string_field(o, "blob").unwrap_or_default();
            let len = json_usize_field(o, "len").unwrap_or(0);
            views.push((va, kind, gpu, blob, len));
        }
    }
    Some(ParsedDispatch {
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

fn json_string_field(s: &str, key: &str) -> Option<String> {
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

fn json_usize_field(s: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let rest = s[i..].trim_start();
    let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    n.parse().ok()
}

fn json_u64_field(s: &str, key: &str) -> Option<u64> {
    json_usize_field(s, key).map(|n| n as u64)
}

fn json_hex_field(s: &str, key: &str) -> Option<u64> {
    let v = json_string_field(s, key)?;
    let v = v.strip_prefix("0x").unwrap_or(&v);
    u64::from_str_radix(v, 16).ok()
}

fn json_usize3_field(s: &str, key: &str) -> Option<[usize; 3]> {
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

pub fn view_kind_from_binding(v: super::list::View) -> ViewKind {
    match v {
        super::list::View::Cbv => ViewKind::Cbv,
        super::list::View::Srv => ViewKind::Srv,
        super::list::View::Uav => ViewKind::Uav,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_id_stable_for_same_bytes() {
        let a = blob_id(b"hello-frame-trace");
        let b = blob_id(b"hello-frame-trace");
        assert_eq!(a, b);
        assert_ne!(blob_id(b"other"), a);
    }

    #[test]
    fn coalesce_dirty_merges_adjacent_pages() {
        let page = 4096usize;
        let pages = vec![0x1000, 0x2000, 0x3000, 0x5000];
        let r = coalesce_dirty(&pages, page);
        assert_eq!(r, vec![(0x1000, 3 * 4096), (0x5000, 4096)]);
    }

    #[test]
    fn round_trip_run_two_frames() {
        let dir = std::env::temp_dir().join(format!(
            "victory-run-trace-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut t = Trace {
            cfg: Config {
                start: 100,
                count: 2,
                dir: dir.clone(),
                dump_present: false,
                world_at: None,
            },
            open: None,
            open_frame: 0,
            blobs: HashMap::new(),
            bytes_referenced: 0,
            bytes_dumped: 0,
            frames_flushed: 0,
            total_counts: Counts::default(),
            files_ready: false,
            finished: false,
        };
        ensure_files(&mut t).unwrap();

        for (frame, marker) in [(100u64, 0xAAu8), (101u64, 0xBBu8)] {
            let bytes = vec![marker; 64];
            let id = blob_id(&bytes);
            t.blobs.insert(id, bytes.clone());
            t.bytes_referenced += 64;
            t.bytes_dumped += 64;
            let acc = FrameAccum {
                cmds: vec![
                    CmdRec::Pass { kind: "compute" },
                    CmdRec::Dispatch(DispatchRec {
                        pipe: format!("compute_frame{frame}"),
                        groups: [1, 1, 1],
                        tpg: [8, 8, 1],
                        root_args: vec![1, 2, 3, 4],
                        views: vec![RootViewBlob {
                            title_va: 0x1000,
                            kind: ViewKind::Cbv,
                            bytes,
                            gpu_va: 0x2000,
                        }],
                        heap: false,
                        indirect: false,
                    }),
                ],
                counts: Counts {
                    dispatches: 1,
                    compute_passes: 1,
                    ..Counts::default()
                },
                bytes_referenced: 64,
                dirty_ranges: vec![(0x1000, 4096)],
                ..FrameAccum::default()
            };
            append_frame(
                &t,
                frame,
                &acc,
                &Timings {
                    wall_ms: 336.0,
                    execute_ms: 100.0,
                    gpu_ms: 151.0,
                    host_ms: 221.0,
                    lock_held_ms: 221.0,
                    cmds: 1,
                    dispatches: 1,
                    passes_compute: 1,
                    ..Timings::default()
                },
            )
            .unwrap();
            t.frames_flushed += 1;
            t.total_counts.dispatches += 1;
            t.total_counts.compute_passes += 1;
        }
        write_manifest(&t).unwrap();

        let man = fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(man.contains("\"version\": 2"));
        assert!(man.contains("\"start\": 100"));
        assert!(man.contains("\"frames\": 2"));
        assert!(man.contains("\"substrates\""));

        let cmds = fs::read_to_string(dir.join("commands.jsonl")).unwrap();
        assert_eq!(cmds.lines().count(), 4); // pass+dispatch × 2
        let d = parse_dispatch_line(cmds.lines().nth(1).unwrap()).unwrap();
        assert_eq!(d.frame, Some(100));
        assert_eq!(d.views[0].1, ViewKind::Cbv);

        let frames = fs::read_to_string(dir.join("frames.jsonl")).unwrap();
        assert!(frames.contains("\"host_ms\":221"));
        assert!(frames.contains("\"dirty_ranges\":1"));

        let dirty = fs::read_to_string(dir.join("dirty.jsonl")).unwrap();
        assert!(dirty.contains("0x1000"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn present_dump_writes_hash_meta() {
        let dir = std::env::temp_dir().join(format!(
            "victory-present-dump-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let bgra = vec![1u8, 2, 3, 255, 4, 5, 6, 255];
        write_present_dump(&dir, 42, 2, 1, &bgra).unwrap();
        assert!(dir.join("presents/42.bgra").is_file());
        let meta = fs::read_to_string(dir.join("presents/42.json")).unwrap();
        assert!(meta.contains("\"width\":2"));
        assert!(meta.contains("\"hash\":"));
        let _ = fs::remove_dir_all(&dir);
    }
}
