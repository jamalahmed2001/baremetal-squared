//! `VICTORY_TRACE_FRAME=<n>[,<dir>]`: one present's cmds + dirty root-view bytes, outside the repo.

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
/// Soft cap on unique blob bytes written for one frame.
const TRACE_BLOB_CAP: u64 = 1 << 30;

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

#[derive(Default, Debug)]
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

struct Trace {
    target: u64,
    dir: PathBuf,
    /// Commands recorded for the target frame (while `presented()+1 == target`).
    cmds: Vec<CmdRec>,
    counts: Counts,
    /// Unique resource blobs: sha256 hex → bytes.
    blobs: HashMap<[u8; 32], Vec<u8>>,
    /// Sum of all view dump lengths before dedup (referenced bytes).
    bytes_referenced: u64,
    flushed: bool,
}

#[derive(Clone, Debug)]
enum CmdRec {
    Dispatch(DispatchRec),
    Draw { pipe: String },
    Blit { kind: &'static str },
    Clear,
}

static CONFIG: OnceLock<Option<(u64, PathBuf)>> = OnceLock::new();
static STATE: Mutex<Option<Trace>> = Mutex::new(None);
static DONE: AtomicBool = AtomicBool::new(false);

fn config() -> Option<&'static (u64, PathBuf)> {
    CONFIG
        .get_or_init(|| {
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
            Some((target, dir))
        })
        .as_ref()
}

/// Whether the switch is set (any frame). Cheap after the first read.
pub fn configured() -> bool {
    config().is_some()
}

/// True while the host is recording the target frame's submits.
pub fn capturing() -> bool {
    let Some((target, _)) = config() else {
        return false;
    };
    if DONE.load(Ordering::Relaxed) {
        return false;
    }
    crate::queue::presented() + 1 == *target
}

fn with_trace<R>(f: impl FnOnce(&mut Trace) -> R) -> Option<R> {
    let (target, dir) = config()?.clone();
    if DONE.load(Ordering::Relaxed) {
        return None;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(Trace {
            target,
            dir,
            cmds: Vec::new(),
            counts: Counts::default(),
            blobs: HashMap::new(),
            bytes_referenced: 0,
            flushed: false,
        });
    }
    guard.as_mut().map(f)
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
        // Mix length + index so short identical prefixes still differ by position.
        let v = h.finish().to_le_bytes();
        out[i * 8..i * 8 + 8].copy_from_slice(&v);
    }
    // Full-content pass for the remaining lanes.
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
        Some(false) => {
            // Partial: keep what safe_read filled; still useful for CBVs.
            out
        }
        None => Vec::new(),
    }
}

/// Record one prepared compute dispatch (call only when [`capturing`]).
pub fn record_dispatch(rec: DispatchRec) {
    let _ = with_trace(|t| {
        t.counts.dispatches += 1;
        let mut dumped: u64 = t.blobs.values().map(|b| b.len() as u64).sum();
        for v in &rec.views {
            t.bytes_referenced += v.bytes.len() as u64;
            if v.bytes.is_empty() || dumped >= TRACE_BLOB_CAP {
                continue;
            }
            let id = blob_id(&v.bytes);
            t.blobs.entry(id).or_insert_with(|| {
                dumped += v.bytes.len() as u64;
                v.bytes.clone()
            });
        }
        t.cmds.push(CmdRec::Dispatch(rec));
    });
}

pub fn record_draw(pipe: &str) {
    let _ = with_trace(|t| {
        t.counts.draws += 1;
        t.cmds.push(CmdRec::Draw {
            pipe: pipe.to_owned(),
        });
    });
}

pub fn record_blit(kind: &'static str) {
    let _ = with_trace(|t| {
        match kind {
            "fill" => t.counts.fills += 1,
            "copy" => t.counts.copies += 1,
            _ => t.counts.blits += 1,
        }
        t.cmds.push(CmdRec::Blit { kind });
    });
}

pub fn record_clear() {
    let _ = with_trace(|t| {
        t.counts.clears += 1;
        t.cmds.push(CmdRec::Clear);
    });
}

pub fn note_pass_kind(kind: &str) {
    let _ = with_trace(|t| match kind {
        "compute" => t.counts.compute_passes += 1,
        "render" => t.counts.render_passes += 1,
        "blit" => t.counts.blit_passes += 1,
        "clear" => t.counts.clear_passes += 1,
        _ => {}
    });
}

/// Present index `frame` just completed (`queue::presented()` after PresentX increments).
/// When it equals the target, flush the trace with the supplied frame-time fields.
pub fn on_present(frame: u64, timings: &Timings) {
    let Some((target, _)) = config() else {
        return;
    };
    if frame != *target || DONE.load(Ordering::Relaxed) {
        return;
    }
    let _ = with_trace(|t| flush(t, timings));
    DONE.store(true, Ordering::Relaxed);
}

/// Frame-time fields the replay uses as reference (ms and counts).
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub wall_ms: f64,
    pub execute_ms: f64,
    pub gpu_ms: f64,
    pub cmds: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub passes_compute: u64,
    pub passes_render: u64,
    pub passes_blit: u64,
    pub passes_clear: u64,
}

fn flush(t: &mut Trace, timings: &Timings) {
    if t.flushed {
        return;
    }
    t.flushed = true;
    if let Err(e) = write_trace(t, timings) {
        tracing::warn!(error = %e, dir = %t.dir.display(), "frame trace not written");
        return;
    }
    let dumped: u64 = t.blobs.values().map(|b| b.len() as u64).sum();
    let fraction = if t.bytes_referenced == 0 {
        0.0
    } else {
        dumped as f64 / t.bytes_referenced as f64
    };
    tracing::warn!(
        frame = t.target,
        dir = %t.dir.display(),
        dispatches = t.counts.dispatches,
        draws = t.counts.draws,
        cmds = t.cmds.len(),
        blobs = t.blobs.len(),
        bytes_referenced = t.bytes_referenced,
        bytes_dumped = dumped,
        dump_fraction = format!("{fraction:.3}"),
        wall_ms = timings.wall_ms,
        gpu_ms = timings.gpu_ms,
        "frame trace written"
    );
}

fn write_trace(t: &Trace, timings: &Timings) -> std::io::Result<()> {
    fs::create_dir_all(&t.dir)?;
    let res_dir = t.dir.join("resources");
    fs::create_dir_all(&res_dir)?;
    for (id, bytes) in &t.blobs {
        let path = res_dir.join(hex32(id));
        if !path.exists() {
            fs::write(path, bytes)?;
        }
    }

    let mut cmds = fs::File::create(t.dir.join("commands.jsonl"))?;
    for (i, c) in t.cmds.iter().enumerate() {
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
                    "{{\"i\":{i},\"kind\":\"dispatch\",\"pipe\":{},\"groups\":[{},{},{}],\"tpg\":[{},{},{}],\"heap\":{},\"indirect\":{},\"root_args_hex\":{},\"views\":[{}]}}",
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
                    "{{\"i\":{i},\"kind\":\"draw\",\"pipe\":{}}}",
                    json_str(pipe)
                )?;
            }
            CmdRec::Blit { kind } => {
                writeln!(
                    cmds,
                    "{{\"i\":{i},\"kind\":\"blit\",\"blit\":\"{kind}\"}}"
                )?;
            }
            CmdRec::Clear => {
                writeln!(cmds, "{{\"i\":{i},\"kind\":\"clear\"}}")?;
            }
        }
    }

    let dumped: u64 = t.blobs.values().map(|b| b.len() as u64).sum();
    let fraction = if t.bytes_referenced == 0 {
        0.0
    } else {
        dumped as f64 / t.bytes_referenced as f64
    };
    let mut man = fs::File::create(t.dir.join("manifest.json"))?;
    writeln!(man, "{{")?;
    writeln!(man, "  \"version\": 1,")?;
    writeln!(man, "  \"frame\": {},", t.target)?;
    writeln!(man, "  \"commands\": {},", t.cmds.len())?;
    writeln!(man, "  \"dispatches\": {},", t.counts.dispatches)?;
    writeln!(man, "  \"draws\": {},", t.counts.draws)?;
    writeln!(man, "  \"blits\": {},", t.counts.blits + t.counts.copies + t.counts.fills)?;
    writeln!(man, "  \"copies\": {},", t.counts.copies)?;
    writeln!(man, "  \"fills\": {},", t.counts.fills)?;
    writeln!(man, "  \"clears\": {},", t.counts.clears)?;
    writeln!(man, "  \"passes_compute\": {},", t.counts.compute_passes)?;
    writeln!(man, "  \"passes_render\": {},", t.counts.render_passes)?;
    writeln!(man, "  \"passes_blit\": {},", t.counts.blit_passes)?;
    writeln!(man, "  \"passes_clear\": {},", t.counts.clear_passes)?;
    writeln!(man, "  \"bytes_referenced\": {},", t.bytes_referenced)?;
    writeln!(man, "  \"bytes_dumped\": {},", dumped)?;
    writeln!(man, "  \"blob_count\": {},", t.blobs.len())?;
    writeln!(man, "  \"dump_fraction\": {fraction:.6},")?;
    writeln!(man, "  \"note\": \"dirty/consumed root-view subset; textures/bindless heap entries not fully dumped\",")?;
    writeln!(man, "  \"timings\": {{")?;
    writeln!(man, "    \"wall_ms\": {},", timings.wall_ms)?;
    writeln!(man, "    \"execute_ms\": {},", timings.execute_ms)?;
    writeln!(man, "    \"gpu_ms\": {},", timings.gpu_ms)?;
    writeln!(man, "    \"cmds\": {},", timings.cmds)?;
    writeln!(man, "    \"draws\": {},", timings.draws)?;
    writeln!(man, "    \"dispatches\": {},", timings.dispatches)?;
    writeln!(man, "    \"passes_compute\": {},", timings.passes_compute)?;
    writeln!(man, "    \"passes_render\": {},", timings.passes_render)?;
    writeln!(man, "    \"passes_blit\": {},", timings.passes_blit)?;
    writeln!(man, "    \"passes_clear\": {}", timings.passes_clear)?;
    writeln!(man, "  }}")?;
    writeln!(man, "}}")?;
    let _ = Path::new(&t.dir);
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
    fn round_trip_dispatch_jsonl() {
        let dir = std::env::temp_dir().join(format!(
            "victory-frame-trace-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut t = Trace {
            target: 42,
            dir: dir.clone(),
            cmds: vec![CmdRec::Dispatch(DispatchRec {
                pipe: "compute_abcd1234".into(),
                groups: [15, 270, 1],
                tpg: [8, 8, 1],
                root_args: vec![0x01, 0x02, 0x03, 0x04, 0, 0, 0, 0, 0x10, 0x20, 0x30, 0x40, 0, 0, 0, 0],
                views: vec![RootViewBlob {
                    title_va: 0x1_0000_1000,
                    kind: ViewKind::Cbv,
                    bytes: vec![0xAA; 64],
                    gpu_va: 0x2000_0000,
                }],
                heap: false,
                indirect: false,
            })],
            counts: Counts {
                dispatches: 1,
                ..Counts::default()
            },
            blobs: HashMap::new(),
            bytes_referenced: 64,
            flushed: false,
        };
        let id = blob_id(&t.cmds[0].as_dispatch().views[0].bytes);
        t.blobs.insert(id, vec![0xAA; 64]);
        write_trace(
            &t,
            &Timings {
                wall_ms: 336.0,
                execute_ms: 100.0,
                gpu_ms: 151.0,
                cmds: 1,
                draws: 0,
                dispatches: 1,
                passes_compute: 1,
                ..Timings::default()
            },
        )
        .unwrap();
        let line = fs::read_to_string(dir.join("commands.jsonl")).unwrap();
        let p = parse_dispatch_line(line.trim()).unwrap();
        assert_eq!(p.pipe, "compute_abcd1234");
        assert_eq!(p.groups, [15, 270, 1]);
        assert_eq!(p.tpg, [8, 8, 1]);
        assert!(!p.heap);
        assert_eq!(p.root_args[0], 0x01);
        assert_eq!(p.views.len(), 1);
        assert_eq!(p.views[0].0, 0x1_0000_1000);
        assert_eq!(p.views[0].1, ViewKind::Cbv);
        assert_eq!(p.views[0].4, 64);
        let man = fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(man.contains("\"frame\": 42"));
        assert!(man.contains("\"wall_ms\": 336"));
        assert!(man.contains("dump_fraction"));
        let _ = fs::remove_dir_all(&dir);
    }

    impl CmdRec {
        fn as_dispatch(&self) -> &DispatchRec {
            match self {
                CmdRec::Dispatch(d) => d,
                _ => panic!("not dispatch"),
            }
        }
    }
}
