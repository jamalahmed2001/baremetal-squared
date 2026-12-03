//! Offline GPU frame capture (`BAREMETAL_FRAME_CAPTURE`). Default off: one OnceLock read, no
//! formatting. Captures stay outside the repo under the configured directory.

use baremetal_backend::resources::{GraphicsBackend, Pass};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const SCHEMA: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub dir: PathBuf,
    pub skip: u64,
    pub count: u64,
}

/// `<dir>,<skip>,<count>` or `<dir>,<first>-<last>`. Bad tails keep defaults skip=100, count=3.
pub fn parse_config(v: &str) -> Config {
    let mut parts = v.split(',');
    let dir = PathBuf::from(parts.next().filter(|d| !d.is_empty()).unwrap_or("."));
    let second = parts.next().unwrap_or("").trim();
    let third = parts.next().map(str::trim);
    if let Some((a, b)) = second.split_once('-') {
        let first: u64 = a.trim().parse().unwrap_or(100);
        let last: u64 = b.trim().parse().unwrap_or(first + 2);
        let count = last.saturating_sub(first).saturating_add(1).max(1);
        return Config { dir, skip: first, count };
    }
    let skip = second.parse().unwrap_or(100);
    let count = third.and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    Config { dir, skip, count }
}

fn config() -> Option<&'static Config> {
    static CFG: OnceLock<Option<Config>> = OnceLock::new();
    CFG.get_or_init(|| {
        std::env::var("BAREMETAL_FRAME_CAPTURE")
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| parse_config(&v))
    })
    .as_ref()
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static LEFT: AtomicI64 = AtomicI64::new(i64::MIN);
static WORLD: AtomicU64 = AtomicU64::new(0);
static LAST_REC: AtomicU64 = AtomicU64::new(0);
static FRAME_IDX: AtomicU64 = AtomicU64::new(0);
static SUB_IDX: AtomicU64 = AtomicU64::new(0);

static WRITER: Mutex<Option<Writer>> = Mutex::new(None);

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub schema: u32,
    pub skip: u64,
    pub count: u64,
    pub frames: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SubmissionFile {
    pub frame: u64,
    pub sub: u64,
    pub waits: usize,
    pub signals: usize,
    pub passes: Vec<PassRec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PassRec {
    pub kind: String,
    pub count: usize,
    pub barrier_before: bool,
    pub pipes: Vec<String>,
    pub groups: Vec<[usize; 3]>,
    pub resources: Vec<usize>,
}

struct Writer {
    dir: PathBuf,
    frames: Vec<u64>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_manifest(path: &Path, man: &Manifest) -> std::io::Result<()> {
    let mut frames = String::new();
    for (i, f) in man.frames.iter().enumerate() {
        if i > 0 {
            frames.push(',');
        }
        frames.push_str(&f.to_string());
    }
    let body = format!(
        "{{\n  \"schema\": {},\n  \"skip\": {},\n  \"count\": {},\n  \"frames\": [{}]\n}}\n",
        man.schema, man.skip, man.count, frames
    );
    std::fs::write(path, body)
}

fn write_submission(path: &Path, sub: &SubmissionFile) -> std::io::Result<()> {
    let mut body = format!(
        "{{\n  \"frame\": {},\n  \"sub\": {},\n  \"waits\": {},\n  \"signals\": {},\n  \"passes\": [\n",
        sub.frame, sub.sub, sub.waits, sub.signals
    );
    for (i, p) in sub.passes.iter().enumerate() {
        if i > 0 {
            body.push_str(",\n");
        }
        let pipes: Vec<_> = p.pipes.iter().map(|s| json_escape(s)).collect();
        let groups: Vec<_> = p
            .groups
            .iter()
            .map(|g| format!("[{},{},{}]", g[0], g[1], g[2]))
            .collect();
        let resources: Vec<_> = p.resources.iter().map(|r| r.to_string()).collect();
        body.push_str(&format!(
            "    {{\"kind\": {}, \"count\": {}, \"barrier_before\": {}, \"pipes\": [{}], \"groups\": [{}], \"resources\": [{}]}}",
            json_escape(&p.kind),
            p.count,
            p.barrier_before,
            pipes.join(","),
            groups.join(","),
            resources.join(",")
        ));
    }
    body.push_str("\n  ]\n}\n");
    std::fs::write(path, body)
}

fn parse_u64_field(text: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\"");
    let i = text.find(&pat)?;
    let rest = &text[i + pat.len()..];
    let rest = rest.trim_start().trim_start_matches(':').trim_start();
    let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

fn parse_frames_array(text: &str) -> Vec<u64> {
    let Some(i) = text.find("\"frames\"") else {
        return Vec::new();
    };
    let rest = &text[i..];
    let Some(start) = rest.find('[') else {
        return Vec::new();
    };
    let Some(end) = rest[start..].find(']') else {
        return Vec::new();
    };
    rest[start + 1..start + end]
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

fn parse_pass_kind_count(obj: &str) -> Option<PassRec> {
    let kind = {
        let k = obj.find("\"kind\"")?;
        let rest = &obj[k + 6..];
        let q1 = rest.find('"')?;
        let q2 = rest[q1 + 1..].find('"')?;
        rest[q1 + 1..q1 + 1 + q2].to_string()
    };
    let count = parse_u64_field(obj, "count")? as usize;
    let barrier_before = obj.contains("\"barrier_before\": true") || obj.contains("\"barrier_before\":true");
    Some(PassRec {
        kind,
        count,
        barrier_before,
        pipes: Vec::new(),
        groups: Vec::new(),
        resources: Vec::new(),
    })
}

fn parse_submission(text: &str) -> Result<SubmissionFile, String> {
    let frame = parse_u64_field(text, "frame").ok_or("missing frame")?;
    let sub = parse_u64_field(text, "sub").ok_or("missing sub")?;
    let waits = parse_u64_field(text, "waits").unwrap_or(0) as usize;
    let signals = parse_u64_field(text, "signals").unwrap_or(0) as usize;
    let mut passes = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("\"kind\"") {
        let slice = &rest[i.saturating_sub(2)..];
        let end = slice.find('}').unwrap_or(slice.len());
        if let Some(p) = parse_pass_kind_count(&slice[..end]) {
            passes.push(p);
        }
        rest = &rest[i + 6..];
    }
    Ok(SubmissionFile { frame, sub, waits, signals, passes })
}

impl Writer {
    fn open(dir: &Path, skip: u64, count: u64) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        write_manifest(dir.join("manifest.json").as_path(), &Manifest { schema: SCHEMA, skip, count, frames: Vec::new() })?;
        Ok(Self { dir: dir.to_path_buf(), frames: Vec::new() })
    }

    fn write_sub(&mut self, sub: &SubmissionFile) -> std::io::Result<()> {
        let frame_dir = self.dir.join(format!("frame_{:04}", sub.frame));
        std::fs::create_dir_all(&frame_dir)?;
        write_submission(frame_dir.join(format!("sub_{:04}.json", sub.sub)).as_path(), sub)?;
        if self.frames.last().copied() != Some(sub.frame) {
            self.frames.push(sub.frame);
            let cfg = config();
            write_manifest(
                self.dir.join("manifest.json").as_path(),
                &Manifest {
                    schema: SCHEMA,
                    skip: cfg.map(|c| c.skip).unwrap_or(0),
                    count: cfg.map(|c| c.count).unwrap_or(0),
                    frames: self.frames.clone(),
                },
            )?;
        }
        Ok(())
    }
}

/// True only while the capture window is open.
pub fn capturing() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Flag unset: false.
pub fn enabled() -> bool {
    config().is_some()
}

/// Advance the world-present counter and open/close the capture window.
/// `recorded` is draws recorded since process start (TRACE_PASSES rule: +1 world when >=500 new).
pub fn on_present(recorded: u64) {
    let Some(cfg) = config() else { return };
    let prev = LAST_REC.swap(recorded, Ordering::Relaxed);
    if recorded.saturating_sub(prev) >= 500 {
        WORLD.fetch_add(1, Ordering::Relaxed);
    }
    let world = WORLD.load(Ordering::Relaxed);
    let left = LEFT.load(Ordering::Relaxed);
    if left < 0 {
        if world >= cfg.skip {
            match Writer::open(&cfg.dir, cfg.skip, cfg.count) {
                Ok(w) => {
                    let _ = std::fs::create_dir_all(cfg.dir.join("resources"));
                    let _ = std::fs::write(
                        cfg.dir.join("resources").join("MISSING"),
                        "resource byte dump not written; touch resources/complete after blobs exist\n",
                    );
                    *WRITER.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
                    LEFT.store(cfg.count as i64, Ordering::Relaxed);
                    ACTIVE.store(true, Ordering::Relaxed);
                    FRAME_IDX.store(0, Ordering::Relaxed);
                    SUB_IDX.store(0, Ordering::Relaxed);
                    tracing::warn!(
                        dir = %cfg.dir.display(),
                        skip = cfg.skip,
                        count = cfg.count,
                        world,
                        "frame capture window open"
                    );
                }
                Err(e) => tracing::warn!("frame capture: cannot create {}: {e}", cfg.dir.display()),
            }
        }
        return;
    }
    let next = left - 1;
    LEFT.store(next, Ordering::Relaxed);
    if next <= 0 {
        ACTIVE.store(false, Ordering::Relaxed);
        LEFT.store(i64::MIN, Ordering::Relaxed);
        *WRITER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        tracing::warn!(world, "frame capture window closed");
        return;
    }
    FRAME_IDX.fetch_add(1, Ordering::Relaxed);
    SUB_IDX.store(0, Ordering::Relaxed);
}

/// Record one `submit_passes` submission while the window is open.
pub fn record_submission<B: GraphicsBackend>(passes: &[Pass<'_, B>], waits: usize, signals: usize) {
    if !capturing() {
        return;
    }
    let frame = FRAME_IDX.load(Ordering::Relaxed);
    let sub = SUB_IDX.fetch_add(1, Ordering::Relaxed);
    let rec = SubmissionFile {
        frame,
        sub,
        waits,
        signals,
        passes: passes.iter().map(pass_rec).collect(),
    };
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = guard.as_mut()
        && let Err(e) = w.write_sub(&rec)
    {
        tracing::warn!("frame capture write failed: {e}");
    }
}

fn pass_rec<B: GraphicsBackend>(pass: &Pass<'_, B>) -> PassRec {
    match pass {
        Pass::Compute(dispatches) => PassRec {
            kind: "compute".into(),
            count: dispatches.len(),
            barrier_before: dispatches.first().is_some_and(|d| d.barrier_before),
            pipes: dispatches
                .iter()
                .map(|d| format!("{:p}", d.pipeline as *const _))
                .collect(),
            groups: dispatches.iter().map(|d| d.groups).collect(),
            resources: dispatches
                .iter()
                .flat_map(|d| d.resources.iter().map(|b| b as *const _ as usize))
                .collect(),
        },
        Pass::Render(r) => PassRec {
            kind: "render".into(),
            count: r.draws.len(),
            barrier_before: r.barrier_before,
            pipes: r
                .draws
                .iter()
                .map(|d| format!("{:p}", d.pipeline as *const _))
                .collect(),
            groups: Vec::new(),
            resources: r
                .draws
                .iter()
                .flat_map(|d| d.resources.iter().map(|b| b as *const _ as usize))
                .collect(),
        },
        Pass::Blit(ops) => PassRec {
            kind: "blit".into(),
            count: ops.len(),
            barrier_before: false,
            pipes: Vec::new(),
            groups: Vec::new(),
            resources: Vec::new(),
        },
        Pass::ClearColorRects { .. } => PassRec {
            kind: "clear_rects".into(),
            count: 1,
            barrier_before: false,
            pipes: Vec::new(),
            groups: Vec::new(),
            resources: Vec::new(),
        },
        Pass::Ambient(_) => PassRec {
            kind: "ambient".into(),
            count: 1,
            barrier_before: false,
            pipes: Vec::new(),
            groups: Vec::new(),
            resources: Vec::new(),
        },
        Pass::Upscale(_) => PassRec {
            kind: "upscale".into(),
            count: 1,
            barrier_before: false,
            pipes: Vec::new(),
            groups: Vec::new(),
            resources: Vec::new(),
        },
    }
}

/// Load a capture directory's manifest (replay / tests).
pub fn load_manifest(dir: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(dir.join("manifest.json")).map_err(|e| e.to_string())?;
    Ok(Manifest {
        schema: parse_u64_field(&text, "schema").unwrap_or(0) as u32,
        skip: parse_u64_field(&text, "skip").unwrap_or(0),
        count: parse_u64_field(&text, "count").unwrap_or(0),
        frames: parse_frames_array(&text),
    })
}

/// Load every submission JSON under `frame_*` in order.
pub fn load_submissions(dir: &Path) -> Result<Vec<SubmissionFile>, String> {
    let man = load_manifest(dir)?;
    let mut out = Vec::new();
    for frame in &man.frames {
        let frame_dir = dir.join(format!("frame_{frame:04}"));
        let mut subs = Vec::new();
        for entry in std::fs::read_dir(&frame_dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("sub_") && name.ends_with(".json") {
                subs.push(entry.path());
            }
        }
        subs.sort();
        for path in subs {
            let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            out.push(parse_submission(&text)?);
        }
    }
    Ok(out)
}

/// Summarise a loaded capture for the replay CLI (counts only, no resource bytes).
pub fn summarise(dir: &Path) -> Result<String, String> {
    let man = load_manifest(dir)?;
    let subs = load_submissions(dir)?;
    let mut compute = 0usize;
    let mut render = 0usize;
    let mut blit = 0usize;
    let mut other = 0usize;
    let mut dispatches = 0usize;
    let mut draws = 0usize;
    for s in &subs {
        for p in &s.passes {
            match p.kind.as_str() {
                "compute" => {
                    compute += 1;
                    dispatches += p.count;
                }
                "render" => {
                    render += 1;
                    draws += p.count;
                }
                "blit" => blit += 1,
                _ => other += 1,
            }
        }
    }
    Ok(format!(
        "schema={} frames={} submissions={} passes_compute={} passes_render={} passes_blit={} other={} dispatches={} draws={}",
        man.schema,
        man.frames.len(),
        subs.len(),
        compute,
        render,
        blit,
        other,
        dispatches,
        draws
    ))
}

/// Resource-byte completeness for the 10% gate. Meta-only captures report missing.
pub fn resource_bytes_ready(dir: &Path) -> bool {
    dir.join("resources").join("complete").is_file()
}

/// Replay scoring from a capture directory: prints structure, and when resource bytes exist notes
/// that Metal resubmit is available. Returns lines for the CLI.
pub fn replay_report(dir: &Path, repeats: u32) -> Result<Vec<String>, String> {
    let summary = summarise(dir)?;
    let mut lines = vec![format!("capture: {summary}")];
    let ready = resource_bytes_ready(dir);
    lines.push(format!("resources_complete={ready}"));
    if !ready {
        lines.push(
            "gate: BLOCKED missing resources/complete (and resource blobs); meta-only cannot match live gpu/ within 10%"
                .into(),
        );
        lines.push(format!("repeats={repeats} skipped (no GPU replay without resource bytes)"));
        return Ok(lines);
    }
    lines.push(format!("repeats={repeats}: resource bytes present; GPU resubmit path not yet wired in this build"));
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parse_skip_count_and_range() {
        assert_eq!(
            parse_config("/tmp/c,120,3"),
            Config { dir: "/tmp/c".into(), skip: 120, count: 3 }
        );
        assert_eq!(
            parse_config("/tmp/c,100-102"),
            Config { dir: "/tmp/c".into(), skip: 100, count: 3 }
        );
        assert_eq!(
            parse_config("/tmp/c"),
            Config { dir: "/tmp/c".into(), skip: 100, count: 3 }
        );
    }

    #[test]
    fn flag_off_means_not_enabled_in_tests() {
        assert!(config().is_none(), "tests do not set BAREMETAL_FRAME_CAPTURE");
        assert!(!enabled());
        assert!(!capturing());
    }

    #[test]
    fn writer_round_trip_counts() {
        let dir = tempdir().unwrap();
        let mut w = Writer::open(dir.path(), 10, 2).unwrap();
        w.write_sub(&SubmissionFile {
            frame: 0,
            sub: 0,
            waits: 1,
            signals: 1,
            passes: vec![PassRec {
                kind: "compute".into(),
                count: 4,
                barrier_before: true,
                pipes: vec!["p".into()],
                groups: vec![[8, 8, 1]],
                resources: vec![1, 2],
            }],
        })
        .unwrap();
        w.write_sub(&SubmissionFile {
            frame: 0,
            sub: 1,
            waits: 0,
            signals: 1,
            passes: vec![PassRec {
                kind: "render".into(),
                count: 2,
                barrier_before: false,
                pipes: vec![],
                groups: vec![],
                resources: vec![],
            }],
        })
        .unwrap();
        let summary = summarise(dir.path()).unwrap();
        assert!(summary.contains("frames=1"), "{summary}");
        assert!(summary.contains("submissions=2"), "{summary}");
        assert!(summary.contains("dispatches=4"), "{summary}");
        assert!(summary.contains("draws=2"), "{summary}");
        assert!(!resource_bytes_ready(dir.path()));
        let report = replay_report(dir.path(), 5).unwrap();
        assert!(report.iter().any(|l| l.contains("BLOCKED")), "{report:?}");
    }
}
