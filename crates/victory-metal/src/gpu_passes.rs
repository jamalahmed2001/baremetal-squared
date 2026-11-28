//! Per-pass GPU timing behind `VICTORY_TRACE_GPU_PASSES=1`. Apple Silicon has no
//! timestamp counter set, so each pass commits in its own command buffer and uses
//! that buffer's `GPUStartTime`/`GPUEndTime`. Kind shares and top labels are the
//! signal; absolute totals can inflate versus an untraced run.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

const TOP_N: usize = 12;
/// Top-label cap (counts/hashes only). Full multi-pipe lists go to `gpu pass pipes:`.
const LABEL_CAP: usize = 192;

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_GPU_PASSES").is_some_and(|v| v == "1"))
}

#[inline]
pub fn one_pass_per_buffer() -> bool {
    enabled()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassKind {
    Compute,
    Render,
    Mesh,
    Blit,
    Clear,
}

impl PassKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Render => "render",
            Self::Mesh => "mesh",
            Self::Blit => "blit",
            Self::Clear => "clear",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

const KINDS: usize = 5;

#[derive(Clone, Debug)]
struct OpenPass {
    kind: PassKind,
    label: String,
    cmds: u32,
    gates: u32,
    mesh_extra: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub kind: PassKind,
    pub label: String,
    pub gpu_ns: u64,
    pub cmds: u32,
    pub gates: u32,
    pub mesh_extra: u32,
}

#[derive(Default)]
struct KindAccum {
    gpu_ns: u64,
    passes: u64,
    cmds: u64,
    gates: u64,
    mesh_extra: u64,
}

struct Store {
    next_id: u32,
    open: HashMap<u32, OpenPass>,
    serials: HashMap<u64, Vec<u32>>,
    kinds: [KindAccum; KINDS],
    top: Vec<Sample>,
    attributed: u64,
}

impl Store {
    fn new() -> Self {
        Self {
            next_id: 1,
            open: HashMap::new(),
            serials: HashMap::new(),
            kinds: std::array::from_fn(|_| KindAccum::default()),
            top: Vec::new(),
            attributed: 0,
        }
    }

    fn open(&mut self, kind: PassKind, label: String, cmds: u32, gates: u32, mesh_extra: u32) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.open.insert(
            id,
            OpenPass {
                kind,
                label,
                cmds,
                gates,
                mesh_extra,
            },
        );
        id
    }

    fn cancel(&mut self, id: u32) {
        self.open.remove(&id);
    }

    fn attach(&mut self, serial: u64, ids: Vec<u32>) {
        if !ids.is_empty() {
            self.serials.insert(serial, ids);
        }
    }

    fn completed(&mut self, serial: u64, total_ns: u64) {
        let Some(ids) = self.serials.remove(&serial) else {
            return;
        };
        if ids.is_empty() {
            return;
        }
        let share = total_ns / ids.len() as u64;
        let rem = total_ns % ids.len() as u64;
        for (i, id) in ids.into_iter().enumerate() {
            let Some(open) = self.open.remove(&id) else {
                continue;
            };
            let gpu_ns = share + u64::from(i == 0) * rem;
            let kind = open.kind.index();
            self.kinds[kind].gpu_ns += gpu_ns;
            self.kinds[kind].passes += 1;
            self.kinds[kind].cmds += u64::from(open.cmds);
            self.kinds[kind].gates += u64::from(open.gates);
            self.kinds[kind].mesh_extra += u64::from(open.mesh_extra);
            self.attributed += 1;
            insert_top(
                &mut self.top,
                Sample {
                    kind: open.kind,
                    label: open.label,
                    gpu_ns,
                    cmds: open.cmds,
                    gates: open.gates,
                    mesh_extra: open.mesh_extra,
                },
            );
        }
    }

    fn snapshot(&mut self) -> Report {
        let kinds = std::array::from_fn(|i| KindTotal {
            kind: match i {
                0 => PassKind::Compute,
                1 => PassKind::Render,
                2 => PassKind::Mesh,
                3 => PassKind::Blit,
                _ => PassKind::Clear,
            },
            gpu_ns: std::mem::take(&mut self.kinds[i].gpu_ns),
            passes: std::mem::take(&mut self.kinds[i].passes),
            cmds: std::mem::take(&mut self.kinds[i].cmds),
            gates: std::mem::take(&mut self.kinds[i].gates),
            mesh_extra: std::mem::take(&mut self.kinds[i].mesh_extra),
        });
        let top = std::mem::take(&mut self.top);
        let attributed = std::mem::take(&mut self.attributed);
        self.serials.clear();
        self.open.clear();
        Report {
            kinds,
            top,
            attributed,
        }
    }
}

fn store() -> &'static Mutex<Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(Store::new()))
}

fn cap_label(label: &str) -> String {
    if label.len() <= LABEL_CAP {
        return label.to_string();
    }
    let mut out = label.chars().take(LABEL_CAP.saturating_sub(1)).collect::<String>();
    out.push('…');
    out
}

fn insert_top(top: &mut Vec<Sample>, sample: Sample) {
    if sample.gpu_ns == 0 && top.len() >= TOP_N {
        return;
    }
    top.push(sample);
    top.sort_by(|a, b| b.gpu_ns.cmp(&a.gpu_ns));
    if top.len() > TOP_N {
        top.truncate(TOP_N);
    }
}

fn gpu_ns(gpu_start: f64, gpu_end: f64) -> u64 {
    let valid =
        gpu_start.is_finite() && gpu_end.is_finite() && gpu_start > 0.0 && gpu_end >= gpu_start;
    if valid {
        ((gpu_end - gpu_start) * 1e9) as u64
    } else {
        0
    }
}

pub fn open(kind: PassKind, label: &str, cmds: u32, gates: u32, mesh_extra: u32) -> u32 {
    if !enabled() {
        return 0;
    }
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .open(kind, cap_label(label), cmds, gates, mesh_extra)
}

pub fn cancel(id: u32) {
    if id == 0 || !enabled() {
        return;
    }
    store().lock().unwrap_or_else(|e| e.into_inner()).cancel(id);
}

pub fn attach(serial: u64, ids: &[u32]) {
    if !enabled() || ids.is_empty() {
        return;
    }
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .attach(serial, ids.iter().copied().filter(|&id| id != 0).collect());
}

pub fn completed(serial: u64, gpu_start: f64, gpu_end: f64) {
    if !enabled() {
        return;
    }
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .completed(serial, gpu_ns(gpu_start, gpu_end));
}

pub fn snapshot() -> Report {
    store().lock().unwrap_or_else(|e| e.into_inner()).snapshot()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KindTotal {
    pub kind: PassKind,
    pub gpu_ns: u64,
    pub passes: u64,
    pub cmds: u64,
    pub gates: u64,
    pub mesh_extra: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub kinds: [KindTotal; KINDS],
    pub top: Vec<Sample>,
    pub attributed: u64,
}

impl Report {
    pub fn total_gpu_ns(&self) -> u64 {
        self.kinds.iter().map(|k| k.gpu_ns).sum()
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total = self.total_gpu_ns();
        write!(
            f,
            " attributed={} total_gpu={:.1}",
            self.attributed,
            total as f64 / 1e6
        )?;
        for k in &self.kinds {
            if k.passes == 0 && k.gpu_ns == 0 {
                continue;
            }
            let pct = if total == 0 {
                0.0
            } else {
                100.0 * k.gpu_ns as f64 / total as f64
            };
            write!(
                f,
                " {name}={gpu:.1}/{pct:.0}% passes={passes} cmds={cmds}",
                name = k.kind.as_str(),
                gpu = k.gpu_ns as f64 / 1e6,
                passes = k.passes,
                cmds = k.cmds,
            )?;
            if k.gates != 0 {
                write!(f, " gates={}", k.gates)?;
            }
            if k.mesh_extra != 0 {
                write!(f, " mesh_extra={}", k.mesh_extra)?;
            }
        }
        if !self.top.is_empty() {
            write!(f, " top=[")?;
            for (i, s) in self.top.iter().enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                write!(
                    f,
                    "{kind}:{ms:.1}ms cmds={cmds}",
                    kind = s.kind.as_str(),
                    ms = s.gpu_ns as f64 / 1e6,
                    cmds = s.cmds,
                )?;
                if s.gates != 0 {
                    write!(f, " gates={}", s.gates)?;
                }
                if s.mesh_extra != 0 {
                    write!(f, " mesh_extra={}", s.mesh_extra)?;
                }
                if !s.label.is_empty() {
                    write!(f, " \"{}\"", s.label)?;
                }
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

pub fn report() {
    if !enabled() {
        return;
    }
    let snapshot = snapshot();
    tracing::warn!("gpu passes:{snapshot}");
}

pub fn label(kind: PassKind, cmds: u32, gates: u32, mesh_extra: u32) -> String {
    let mut s = String::new();
    let _ = write!(&mut s, "{} cmds={cmds}", kind.as_str());
    if gates != 0 {
        let _ = write!(&mut s, " gates={gates}");
    }
    if mesh_extra != 0 {
        let _ = write!(&mut s, " mesh_extra={mesh_extra}");
    }
    s
}

/// Pipeline share of a compute pass: hash name, cmds, `numthreads`, direct groups (or none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePipeShare {
    pub name: String,
    pub cmds: u32,
    pub threads_per_group: [usize; 3],
    pub groups: Option<[usize; 3]>,
}

/// Compute-pass label: shader hash(es), thread-group size, group counts (hashes/counts only).
pub fn compute_label(cmds: u32, gates: u32, pipes: &[ComputePipeShare]) -> String {
    let mut s = String::new();
    let _ = write!(&mut s, "compute cmds={cmds}");
    if gates != 0 {
        let _ = write!(&mut s, " gates={gates}");
    }
    if pipes.is_empty() {
        return s;
    }
    let mut ranked = pipes.to_vec();
    ranked.sort_by(|a, b| b.cmds.cmp(&a.cmds).then_with(|| a.name.cmp(&b.name)));
    if ranked.len() == 1 {
        let p = &ranked[0];
        let _ = write!(
            &mut s,
            " {} tpg={}x{}x{}",
            short_pipe_name(&p.name),
            p.threads_per_group[0],
            p.threads_per_group[1],
            p.threads_per_group[2]
        );
        match p.groups {
            Some(g) => {
                let _ = write!(&mut s, " groups={}x{}x{}", g[0], g[1], g[2]);
            }
            None => {
                let _ = write!(&mut s, " indirect");
            }
        }
        return s;
    }
    let _ = write!(&mut s, " pipes={}", ranked.len());
    for p in ranked.iter().take(3) {
        append_pipe(&mut s, p);
    }
    if ranked.len() > 3 {
        let _ = write!(&mut s, " …");
    }
    s
}

fn append_pipe(s: &mut String, p: &ComputePipeShare) {
    let _ = write!(
        s,
        " {}×{} tpg={}x{}x{}",
        short_pipe_name(&p.name),
        p.cmds,
        p.threads_per_group[0],
        p.threads_per_group[1],
        p.threads_per_group[2]
    );
    match p.groups {
        Some(g) => {
            let _ = write!(s, " groups={}x{}x{}", g[0], g[1], g[2]);
        }
        None => {
            let _ = write!(s, " indirect");
        }
    }
}

/// Uncapped list of every pipe in a multi-pipe compute pass (hashes/counts only).
pub fn log_all_pipes(cmds: u32, gates: u32, pipes: &[ComputePipeShare]) {
    if !enabled() || pipes.len() <= 3 {
        return;
    }
    let mut ranked = pipes.to_vec();
    ranked.sort_by(|a, b| b.cmds.cmp(&a.cmds).then_with(|| a.name.cmp(&b.name)));
    let mut s = String::new();
    let _ = write!(&mut s, "cmds={cmds}");
    if gates != 0 {
        let _ = write!(&mut s, " gates={gates}");
    }
    let _ = write!(&mut s, " pipes={}", ranked.len());
    for p in &ranked {
        append_pipe(&mut s, p);
    }
    tracing::warn!("gpu pass pipes:{s}");
}

fn short_pipe_name(name: &str) -> String {
    let rest = name.strip_prefix("compute ").unwrap_or(name);
    let token = rest.split_whitespace().next().unwrap_or(rest);
    if token.len() <= 16 {
        return token.to_string();
    }
    token.chars().rev().take(16).collect::<String>().chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_gpu_interval_to_one_pass_and_ranks_top() {
        let mut store = Store::new();
        let compute = store.open(PassKind::Compute, "compute cmds=8".into(), 8, 2, 0);
        store.attach(10, vec![compute]);
        store.completed(10, 40_000_000);
        let mesh = store.open(PassKind::Mesh, "mesh cmds=4 mesh_extra=12".into(), 4, 0, 12);
        store.attach(11, vec![mesh]);
        store.completed(11, 90_000_000);
        let report = store.snapshot();
        assert_eq!(report.attributed, 2);
        assert_eq!(report.total_gpu_ns(), 130_000_000);
        assert_eq!(report.kinds[PassKind::Mesh.index()].gpu_ns, 90_000_000);
        assert_eq!(report.kinds[PassKind::Compute.index()].gpu_ns, 40_000_000);
        assert_eq!(report.kinds[PassKind::Mesh.index()].mesh_extra, 12);
        assert_eq!(report.top[0].kind, PassKind::Mesh);
        assert_eq!(report.top[0].gpu_ns, 90_000_000);
        assert_eq!(report.top[1].kind, PassKind::Compute);
        let line = report.to_string();
        assert!(line.contains("mesh=90.0/69%"), "{line}");
        assert!(line.contains("compute=40.0/31%"), "{line}");
        assert!(line.contains("mesh_extra=12"), "{line}");
        assert_eq!(store.snapshot().attributed, 0);
    }

    #[test]
    fn splits_shared_command_buffer_time_across_passes() {
        let mut store = Store::new();
        let ids: Vec<u32> = (0..3)
            .map(|i| store.open(PassKind::Blit, format!("blit {i}"), 1, 0, 0))
            .collect();
        store.attach(7, ids);
        store.completed(7, 30_000_000);
        let report = store.snapshot();
        assert_eq!(report.kinds[PassKind::Blit.index()].passes, 3);
        assert_eq!(report.kinds[PassKind::Blit.index()].gpu_ns, 30_000_000);
        assert_eq!(report.top.len(), 3);
        assert!(report.top.iter().all(|s| s.gpu_ns == 10_000_000));
    }

    #[test]
    fn label_names_counts_without_game_bytes() {
        assert_eq!(
            label(PassKind::Mesh, 4, 2, 12),
            "mesh cmds=4 gates=2 mesh_extra=12"
        );
        assert_eq!(cap_label(&"x".repeat(10)).len(), 10);
        assert_eq!(cap_label(&"y".repeat(200)).chars().count(), LABEL_CAP);
        assert_eq!(gpu_ns(1.0, 1.04), 40_000_000);
        assert_eq!(gpu_ns(0.0, 1.0), 0);
    }

    #[test]
    fn compute_label_names_one_pipeline_by_hash_and_groups() {
        let pipes = [ComputePipeShare {
            name: "compute deadbeefcafef00d".into(),
            cmds: 15,
            threads_per_group: [8, 8, 1],
            groups: Some([64, 64, 1]),
        }];
        let line = compute_label(15, 0, &pipes);
        assert_eq!(
            line,
            "compute cmds=15 deadbeefcafef00d tpg=8x8x1 groups=64x64x1"
        );
        assert!(line.len() <= LABEL_CAP, "{line}");
    }

    #[test]
    fn compute_label_ranks_mixed_pipelines_without_game_bytes() {
        let pipes = [
            ComputePipeShare {
                name: "compute aaaaaaaaaaaaaaaa".into(),
                cmds: 100,
                threads_per_group: [64, 1, 1],
                groups: Some([1, 1, 1]),
            },
            ComputePipeShare {
                name: "compute bbbbbbbbbbbbbbbb".into(),
                cmds: 900,
                threads_per_group: [64, 1, 1],
                groups: None,
            },
            ComputePipeShare {
                name: "compute cccccccccccccccc".into(),
                cmds: 50,
                threads_per_group: [8, 8, 1],
                groups: Some([4, 4, 1]),
            },
            ComputePipeShare {
                name: "compute dddddddddddddddd".into(),
                cmds: 10,
                threads_per_group: [64, 1, 1],
                groups: Some([2, 1, 1]),
            },
        ];
        let line = compute_label(1060, 3, &pipes);
        assert!(line.starts_with("compute cmds=1060 gates=3 pipes=4"), "{line}");
        assert!(line.contains("bbbbbbbbbbbbbbbb×900 tpg=64x1x1 indirect"), "{line}");
        assert!(line.contains("aaaaaaaaaaaaaaaa×100 tpg=64x1x1 groups=1x1x1"), "{line}");
        assert!(line.contains("cccccccccccccccc×50 tpg=8x8x1 groups=4x4x1"), "{line}");
        assert!(line.contains('…'), "{line}");
        assert!(line.len() <= LABEL_CAP, "{line}");
        assert_eq!(short_pipe_name("compute deadbeefcafef00d by thread counts"), "deadbeefcafef00d");
        assert_eq!(
            short_pipe_name("compute 0123456789abcdef0123456789abcdef"),
            "0123456789abcdef"
        );
        // Full dump names every pipe, including the 4th the top label drops.
        let mut full = String::from("cmds=1060 gates=3 pipes=4");
        let mut ranked = pipes.to_vec();
        ranked.sort_by(|a, b| b.cmds.cmp(&a.cmds).then_with(|| a.name.cmp(&b.name)));
        for p in &ranked {
            append_pipe(&mut full, p);
        }
        assert!(full.contains("dddddddddddddddd×10 tpg=64x1x1 groups=2x1x1"), "{full}");
    }
}
