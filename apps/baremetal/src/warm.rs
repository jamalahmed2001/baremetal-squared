//! The native host's warm-up: the containers earlier runs kept
//! (`baremetal_gpu::native::shaders::keep`) are translated into the cache a run reads
//! (`<cache>/native-shaders`), by the run's own code, with no title running. It is for the first
//! run after the translator changed, whose cache is empty. Ways in: `baremetal translate
//! --cache` on a Mac ([`native`]: every kept container), `baremetal prewarm --manifest` /
//! `translate --cache --manifest` ([`manifest`]: offline PSO archive replay), and a run itself,
//! before it starts the title ([`before_title`]: the containers the last runs used, then the
//! compute pipelines of those a run bound).
//!
//! It goes from what runs saw, not from the game's files: the title hands the native host pieces
//! and the container is put together there, so a container found in a file has another cache key.
//! The plain translation is made (`native::shaders::translate`, what a run's prewarm asks for),
//! and `--cache` also links the mesh+pixel pairs earlier runs drew ([`link`]). The translations a
//! run asks for by how a shader is drawn (rectangle lists, extra parameters, thread counts) and
//! the render pipelines, which need a run's state, are still the run's.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

use baremetal_gpu::native::shaders;
use baremetal_shader::HwStage;
use baremetal_shader::emit::HostShader;

pub fn native(jobs: Option<usize>) -> anyhow::Result<()> {
    let dir = baremetal_core::Config::load()?.cache_subdir("native-shaders")?;
    let Some(cache) = baremetal_gpu::shader_cache::use_native_cache(dir.clone()) else {
        anyhow::bail!("no native shader cache in {}", dir.display());
    };
    let files = shaders::kept();
    anyhow::ensure!(
        !files.is_empty(),
        "no containers kept in {} yet: run the title once, then warm up after the translator changes",
        dir.join("containers").display()
    );
    let threads = jobs.unwrap_or_else(cores);
    let started = Instant::now();
    let ([cached_ok, translated, refused, damaged, cached_refused], _) =
        translate(&files, threads, true, &Progress::new(), None, &[]);
    let cached = cached_ok + cached_refused;
    println!("cache        {}", cache.display());
    println!(
        "containers   {} in {:.1} s: {cached} already cached, {translated} translated, {refused} refused, {damaged} damaged",
        files.len(),
        started.elapsed().as_secs_f64()
    );
    let pairs = shaders::linked_pairs();
    let started = Instant::now();
    let [cached, linked, refused, damaged] = link(&pairs, threads);
    println!(
        "mesh pairs   {} in {:.1} s: {cached} already cached, {linked} linked, {refused} refused, {damaged} damaged",
        pairs.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Links the mesh+pixel pairs earlier runs linked (`shaders::linked_pairs`) into the linked
/// shader cache on `threads` workers: a draw of a mesh program links it to its pixel program, a
/// translation of its own, and after a translator change a run puts off the world's first frame's
/// mesh draws until those are made. Returns how many were cached already, linked now, refused
/// now, and missing or damaged (a container a run kept is gone or cut short).
fn link(pairs: &[(PathBuf, Option<PathBuf>)], threads: usize) -> [usize; 4] {
    let counts = [const { AtomicUsize::new(0) }; 4];
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, pairs.len().max(1)) {
            s.spawn(|| {
                while let Some((mesh, pixel)) = pairs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mesh = shaders::read_kept(mesh);
                    let pixel = pixel.as_deref().map(shaders::read_kept);
                    let read = match (mesh, pixel) {
                        (Some(mesh), None) => Some(shaders::link(&mesh, None)),
                        (Some(mesh), Some(Some(pixel))) => Some(shaders::link(&mesh, Some(&pixel))),
                        _ => None,
                    };
                    let k = match read {
                        Some((true, _)) => 0,
                        Some((false, true)) => 1,
                        Some((false, false)) => 2,
                        None => 3,
                    };
                    counts[k].fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    counts.map(AtomicUsize::into_inner)
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Containers a run used within this long of the newest one are the last runs': a run dates each
/// container it uses (`prewarm::keep`), and each change to how the host puts containers together
/// leaves a set of about 20,000 no run asks for again. shortcut: a fixed span, so containers used
/// only in a session more than this before the last one are left to that run's prewarm; keep a
/// list per run if that ever matters.
const RECENT: Duration = Duration::from_secs(6 * 3600);

const SIZE_LIMITS_KIB: [u64; 8] = [16, 32, 64, 96, 112, 128, 160, u64::MAX];

#[derive(Clone, Copy)]
struct TranslationJob {
    index: usize,
    group: usize,
    representative: bool,
}

struct TranslationGroup {
    class: usize,
    remaining: usize,
    estimated_misses_left: f64,
}

#[derive(Clone, Copy, Default)]
struct Timings {
    total: Duration,
    samples: usize,
}

impl Timings {
    fn record(&mut self, elapsed: Duration) {
        self.total += elapsed;
        self.samples += 1;
    }

    fn mean(self) -> Option<f64> {
        (self.samples != 0).then(|| self.total.as_secs_f64() / self.samples as f64)
    }
}

struct TranslationEta {
    groups: Vec<TranslationGroup>,
    cached: Timings,
    translated: [Timings; SIZE_LIMITS_KIB.len()],
    representative: [Timings; SIZE_LIMITS_KIB.len()],
    pending_representatives: [usize; SIZE_LIMITS_KIB.len()],
    workers: usize,
}

impl TranslationEta {
    /// Probe early and late entries of each size so a partial cache can differ across the queue.
    /// Start representative misses first to learn the costs on this machine. All other jobs keep
    /// their original order. The probes are ordinary translations and count toward completion.
    fn plan(
        sizes: &[u64],
        workers: usize,
        cached: impl Fn(usize) -> bool,
    ) -> (Vec<TranslationJob>, Self) {
        let mut by_size: [Vec<usize>; SIZE_LIMITS_KIB.len()] = std::array::from_fn(|_| Vec::new());
        for (index, size) in sizes.iter().enumerate() {
            let class = SIZE_LIMITS_KIB.partition_point(|limit| size / 1024 >= *limit);
            by_size[class].push(index);
        }
        let mut groups = Vec::new();
        let mut jobs = vec![
            TranslationJob {
                index: 0,
                group: 0,
                representative: false
            };
            sizes.len()
        ];
        let mut probes: [Vec<usize>; SIZE_LIMITS_KIB.len()] = std::array::from_fn(|_| Vec::new());
        for (class, indices) in by_size.into_iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            for chunk in indices.chunks(indices.len().div_ceil(4)) {
                let samples = chunk.len().min(4);
                let misses = (0..samples)
                    .map(|sample| chunk[(2 * sample + 1) * chunk.len() / (2 * samples)])
                    .filter(|&index| !cached(index));
                let before = probes[class].len();
                probes[class].extend(misses);
                let misses = probes[class].len() - before;
                for &index in chunk {
                    jobs[index] = TranslationJob {
                        index,
                        group: groups.len(),
                        representative: false,
                    };
                }
                groups.push(TranslationGroup {
                    class,
                    remaining: chunk.len(),
                    estimated_misses_left: chunk.len() as f64 * misses as f64 / samples as f64,
                });
            }
            for &index in &probes[class] {
                jobs[index].representative = true;
            }
        }

        let mut early = vec![false; jobs.len()];
        let mut ordered = Vec::with_capacity(jobs.len());
        for fraction in [1, 3, 5, 7] {
            for probes in probes.iter().rev().filter(|probes| !probes.is_empty()) {
                let index = probes[fraction * probes.len() / 8];
                if !early[index] {
                    ordered.push(jobs[index]);
                    early[index] = true;
                }
            }
        }
        ordered.extend(jobs.into_iter().filter(|job| !early[job.index]));

        (
            ordered,
            Self {
                groups,
                cached: Timings::default(),
                translated: Default::default(),
                representative: Default::default(),
                pending_representatives: probes.map(|probes| probes.len()),
                workers,
            },
        )
    }

    fn complete(&mut self, job: TranslationJob, hit: Option<bool>, elapsed: Duration) {
        let group = &mut self.groups[job.group];
        group.remaining -= 1;
        if job.representative {
            self.pending_representatives[group.class] -= 1;
        }
        match hit {
            Some(true) => self.cached.record(elapsed),
            Some(false) => {
                group.estimated_misses_left = (group.estimated_misses_left - 1.0).max(0.0);
                self.translated[group.class].record(elapsed);
                if job.representative {
                    self.representative[group.class].record(elapsed);
                }
            }
            None => {}
        }
    }

    fn seconds(&self) -> Option<u64> {
        let mut worker_seconds = 0.0;
        for group in self.groups.iter().filter(|group| group.remaining != 0) {
            let remaining = group.remaining as f64;
            // Completed hits do not predict the next jobs: they finish before slower misses.
            let misses = group.estimated_misses_left.min(remaining);
            let hits = remaining - misses;
            if hits > 0.0 {
                worker_seconds += hits * self.cached.mean()?;
            }
            if misses > 0.0 {
                let class = group.class;
                let time = self.representative[class].mean().or_else(|| {
                    let ordinary = self.translated[class];
                    if ordinary.samples >= 2 || self.pending_representatives[class] == 0 {
                        ordinary.mean()
                    } else {
                        None
                    }
                })?;
                worker_seconds += misses * time;
            }
        }
        Some((worker_seconds / self.workers as f64).ceil() as u64)
    }
}

/// Where the prewarm before the title is, for the window: the step (0 none, 1 translating, 2
/// compiling compute pipelines), how many of how many are done, how many were refused, since when.
pub struct Progress {
    step: AtomicUsize,
    total: AtomicUsize,
    done: AtomicUsize,
    refused: AtomicUsize,
    translation: Mutex<Option<TranslationEta>>,
    since: Mutex<Option<Instant>>,
    /// `(when, done)` every [`SAMPLE`], back to [`WINDOW`], for the compute pipeline ETA.
    marks: Mutex<VecDeque<(Instant, usize)>>,
}

const SAMPLE: Duration = Duration::from_secs(5);
const WINDOW: Duration = Duration::from_secs(30);

pub static PROGRESS: Progress = Progress::new();

impl Progress {
    const fn new() -> Self {
        Progress {
            step: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            refused: AtomicUsize::new(0),
            translation: Mutex::new(None),
            since: Mutex::new(None),
            marks: Mutex::new(VecDeque::new()),
        }
    }

    fn start(&self, step: usize, total: usize, translation: Option<TranslationEta>) {
        let mut since = self.since.lock().unwrap_or_else(|e| e.into_inner());
        self.marks.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.done.store(0, Ordering::Relaxed);
        self.refused.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
        *self.translation.lock().unwrap_or_else(|e| e.into_inner()) = translation;
        self.step.store(step, Ordering::Relaxed);
        *since = Some(Instant::now());
    }

    /// What to show, and how far along the bar is (0 to 1); `None` when nothing is being prepared.
    pub fn shown(&self) -> Option<(String, f64)> {
        let since = self.since.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed = (*since)?.elapsed();
        let [step, done, total, refused] =
            [&self.step, &self.done, &self.total, &self.refused].map(|a| a.load(Ordering::Relaxed));
        let remaining = total.saturating_sub(done);
        if step == 1 {
            let translation = self.translation.lock().unwrap_or_else(|e| e.into_inner());
            let eta = translation.as_ref()?;
            let finishing = remaining <= eta.workers;
            let left = if finishing { None } else { eta.seconds() };
            return progress_text(step, done, total, refused, left).map(|(mut text, fraction)| {
                if remaining != 0 && left.is_none() {
                    text += if finishing {
                        ", finishing last shaders"
                    } else {
                        ", estimating time"
                    };
                }
                (text, fraction)
            });
        }
        let now = Instant::now();
        let mut marks = self.marks.lock().unwrap_or_else(|e| e.into_inner());
        if marks.back().is_none_or(|m| now - m.0 >= SAMPLE) {
            marks.push_back((now, done));
        }
        // The oldest mark kept is the newest one at least WINDOW old.
        while marks.get(1).is_some_and(|m| now - m.0 >= WINDOW) {
            marks.pop_front();
        }
        let recent = marks.front().map(|m| (done.saturating_sub(m.1), now - m.0));
        progress_text(
            step,
            done,
            total,
            refused,
            compute_eta(done, total, elapsed, recent),
        )
    }
}

fn compute_eta(
    done: usize,
    total: usize,
    elapsed: Duration,
    recent: Option<(usize, Duration)>,
) -> Option<u64> {
    (done > 0 && done < total && done * 50 >= total).then(|| {
        let (n, span) = recent
            .filter(|(n, span)| *n > 0 && *span >= Duration::from_secs(10))
            .unwrap_or((done, elapsed));
        (span.as_secs_f64() * (total - done) as f64 / n as f64).ceil() as u64
    })
}

fn progress_text(
    step: usize,
    done: usize,
    total: usize,
    refused: usize,
    left: Option<u64>,
) -> Option<(String, f64)> {
    let what = match step {
        1 => "Preparing shaders",
        2 => "Compiling compute pipelines",
        _ => return None,
    };
    let done = done.min(total);
    let mut text = format!("{what}: {done} / {total}");
    if refused > 0 {
        text += &format!(", {refused} refused");
    }
    if let Some(left) = left {
        if left >= 60 {
            text += &format!(", about {} min {:02} s left", left / 60, left % 60);
        } else {
            text += &format!(", about {left} s left");
        }
    }
    Some((
        text,
        if total == 0 {
            1.0
        } else {
            done as f64 / total as f64
        },
    ))
}

/// The kept containers to prepare before the title: those used within [`RECENT`] of the newest
/// (or explicitly named in `required`, e.g. `BAREMETAL_PSO_MANIFEST`), ordered by `first` then name.
fn select_with_required(
    files: Vec<(PathBuf, SystemTime, u64)>,
    first: &[&str],
    required: &HashSet<&str>,
) -> Vec<(PathBuf, u64)> {
    let Some(newest) = files.iter().map(|f| f.1).max() else {
        return Vec::new();
    };
    let rank: std::collections::HashMap<&str, usize> =
        first.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let mut recent: Vec<_> = files
        .into_iter()
        .filter(|f| {
            newest.duration_since(f.1).is_ok_and(|age| age <= RECENT)
                || f.0
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| required.contains(n))
        })
        .map(|(p, _, size)| {
            (
                p.file_name()
                    .and_then(|n| n.to_str())
                    .and_then(|n| rank.get(n))
                    .copied()
                    .unwrap_or(usize::MAX),
                p,
                size,
            )
        })
        .collect();
    recent.sort();
    recent.into_iter().map(|(_, p, size)| (p, size)).collect()
}

/// The kept containers to prepare before the title: those used within [`RECENT`] of the newest,
/// the ones in the list of first binds (`first`, in its order) first, then the others by name.
#[cfg(test)]
fn select(files: Vec<(PathBuf, SystemTime, u64)>, first: &[&str]) -> Vec<(PathBuf, u64)> {
    select_with_required(files, first, &HashSet::new())
}

#[cfg(target_os = "macos")]
type ManifestEntry = baremetal_gpu::native::pipeline_manifest::PipelineManifestKey;

#[cfg(target_os = "macos")]
fn parse_pso_manifest_entries(text: &str) -> Vec<ManifestEntry> {
    baremetal_gpu::native::pipeline_manifest::parse_manifest_entries(text)
}

#[cfg(not(target_os = "macos"))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct ManifestEntry {
    hashes: Vec<String>,
}

#[cfg(not(target_os = "macos"))]
fn parse_pso_manifest_entries(_text: &str) -> Vec<ManifestEntry> {
    Vec::new()
}

#[cfg(test)]
fn parse_pso_manifest(text: &str) -> Vec<String> {
    hashes_of_entries(&parse_pso_manifest_entries(text))
}

/// Entries from `BAREMETAL_PSO_MANIFEST` (`compute`/`render`/`mesh` lines); empty if unset/missing.
fn pso_manifest_entries() -> Vec<ManifestEntry> {
    let Ok(path) = std::env::var("BAREMETAL_PSO_MANIFEST") else {
        return Vec::new();
    };
    let path = path.trim();
    if path.is_empty() || path == "0" {
        return Vec::new();
    }
    match std::fs::read_to_string(path) {
        Ok(t) => parse_pso_manifest_entries(&t),
        Err(_) => Vec::new(),
    }
}

fn hashes_of_entries(entries: &[ManifestEntry]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for entry in entries {
        #[cfg(target_os = "macos")]
        let hashes = entry.stages.iter().map(|s| s.hash.clone());
        #[cfg(not(target_os = "macos"))]
        let hashes = entry.hashes.iter().cloned();
        for hash in hashes {
            if seen.insert(hash.clone()) {
                out.push(hash);
            }
        }
    }
    out
}

/// Unique `(mesh, pixel)` kept-container paths directly named by `ManifestKind::Mesh` entries.
#[cfg(target_os = "macos")]
fn manifest_mesh_pairs(
    entries: &[ManifestEntry],
    containers: &std::collections::HashMap<String, PathBuf>,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    use baremetal_gpu::native::pipeline_manifest::ManifestKind;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for entry in entries {
        if entry.kind != ManifestKind::Mesh {
            continue;
        }
        let Some(mesh_hash) = entry.primary_hash() else {
            continue;
        };
        let Some(mesh_path) = containers.get(mesh_hash) else {
            continue;
        };
        let pixel_hash = entry.pixel_hash();
        let pixel_path = match pixel_hash {
            Some(ph) => match containers.get(ph) {
                Some(p) => Some(p.clone()),
                None if entry.requires_pixel() => continue,
                None => None,
            },
            None => None,
        };
        let key = (mesh_hash.to_owned(), pixel_hash.map(str::to_owned));
        if seen.insert(key) {
            out.push((mesh_path.clone(), pixel_path));
        }
    }
    out
}

fn merge_unique_pairs(
    existing: Vec<(PathBuf, Option<PathBuf>)>,
    extra: Vec<(PathBuf, Option<PathBuf>)>,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    let mut seen: HashSet<(PathBuf, Option<PathBuf>)> = existing.iter().cloned().collect();
    let mut out = existing;
    for pair in extra {
        if seen.insert(pair.clone()) {
            out.push(pair);
        }
    }
    out
}

/// One shard ≥32 MiB, or ≥256 MiB across `pipelines-*.metalarchive` files, counts as warm.
fn archive_sizes_are_warm(sizes: &[u64]) -> bool {
    const SUBSTANTIAL_BYTES: u64 = 32 * 1024 * 1024;
    const TOTAL_WARM_BYTES: u64 = 256 * 1024 * 1024;
    let total: u64 = sizes.iter().copied().fold(0, u64::saturating_add);
    sizes.iter().any(|&n| n >= SUBSTANTIAL_BYTES) || total >= TOTAL_WARM_BYTES
}

/// Offline prewarm writes ~30–180 MiB parts (below the 256 MiB "big" cap in `archive.rs`).
fn pipeline_archive_is_warm() -> bool {
    let Some(dir) = baremetal_core::Config::load()
        .ok()
        .and_then(|c| c.cache_subdir("native-shaders").ok())
        .map(|d| d.join("metal"))
    else {
        return false;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let sizes: Vec<u64> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_string_lossy();
            (n.starts_with("pipelines-") && n.ends_with(".metalarchive"))
                .then(|| e.metadata().map(|m| m.len()).unwrap_or(0))
        })
        .collect();
    archive_sizes_are_warm(&sizes)
}

/// Skip startup compute prewarm ONLY when a manifest is active, the archive is warm, every
/// bound compute shader has its converted library in the MSC disk cache, AND every bound compute
/// PSO's membership in the loaded `.metalarchive` has been verified (fail closed on unverified
/// archive membership so startup never silently skips missing archive entries).
fn should_skip_compute_prewarm(
    has_manifest: bool,
    archive_warm: bool,
    all_msc_cached: bool,
    all_archive_verified: bool,
) -> bool {
    has_manifest && archive_warm && all_msc_cached && all_archive_verified
}

/// Whether `bytes` is a console shader container holding a compute stage (`HwStage::Cs`).
fn is_compute_container(bytes: &[u8]) -> bool {
    let Ok(c) = baremetal_shader::Container::parse(bytes) else {
        return false;
    };
    c.part(baremetal_shader::FourCC::DXIL)
        .or(c.part(baremetal_shader::FourCC::ACCC))
        .and_then(|part| baremetal_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(|p| p.stage == HwStage::Cs))
}

/// Discover every valid kept `HwStage::Cs` container file in `files`, sorted deterministically.
fn discover_compute_containers(files: &[PathBuf], threads: usize) -> Vec<PathBuf> {
    let next = AtomicUsize::new(0);
    let found = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, files.len().max(1)) {
            s.spawn(|| {
                let mut local = Vec::new();
                while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if shaders::read_kept(file).is_some_and(|b| is_compute_container(&b)) {
                        local.push(file.clone());
                    }
                }
                if !local.is_empty() {
                    found
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(local);
                }
            });
        }
    });
    let mut out = found.into_inner().unwrap_or_else(|e| e.into_inner());
    out.sort();
    out
}

/// Before a run starts the title (`BAREMETAL_PREWARM_FIRST=0` turns it off): the containers the
/// last runs used are translated on every core, then the compute pipelines of those a run bound
/// are made into the host's library, while the window shows [`PROGRESS`]. The title's own timers
/// start with it, and it trips its watchdog after 30 s without a frame, so this cannot wait inside
/// the title. A warm cache makes it a few seconds of reading. Refusals are counted and shown, never fatal.
pub fn before_title() {
    if !baremetal_core::switches::PREWARM_FIRST.on() {
        tracing::info!("no prewarm before the title (BAREMETAL_PREWARM_FIRST=0)");
        return;
    }
    let dated = shaders::kept().into_iter().filter_map(|p| {
        let metadata = std::fs::metadata(&p).ok()?;
        Some((p, metadata.modified().ok()?, metadata.len()))
    });
    let first_file = baremetal_gpu::shader_cache::first_binds_file()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_default();
    let mut first_owned: Vec<String> = first_file
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    let manifest_entries = pso_manifest_entries();
    let manifest = hashes_of_entries(&manifest_entries);
    if !manifest.is_empty() {
        let mut known: HashSet<String> = first_owned.iter().cloned().collect();
        let mut added = 0usize;
        for hash in &manifest {
            if known.insert(hash.clone()) {
                first_owned.push(hash.clone());
                added += 1;
            }
        }
        tracing::info!(
            manifest = manifest.len(),
            added,
            "PSO manifest hashes merged into first-binds for prewarm"
        );
        let want: HashSet<&str> = manifest.iter().map(String::as_str).collect();
        let kept_map: std::collections::HashMap<String, PathBuf> = shaders::kept()
            .into_iter()
            .filter_map(|p| {
                let name = p.file_name()?.to_str()?.to_owned();
                want.contains(name.as_str()).then_some((name, p))
            })
            .collect();
        let existing_pairs: Vec<_> = shaders::linked_pairs()
            .into_iter()
            .filter(|(mesh, pixel)| {
                fn name(p: &PathBuf) -> Option<&str> {
                    p.file_name().and_then(|n| n.to_str())
                }
                name(mesh).is_some_and(|h| want.contains(h))
                    || pixel.as_ref().and_then(name).is_some_and(|h| want.contains(h))
            })
            .collect();
        let pairs = merge_unique_pairs(
            existing_pairs,
            manifest_mesh_pairs(&manifest_entries, &kept_map),
        );
        if !pairs.is_empty() {
            let link_workers = cores().min(pairs.len()).max(1);
            let [cached, linked, refused, damaged] = link(&pairs, link_workers);
            tracing::info!(
                pairs = pairs.len(),
                cached,
                linked,
                refused,
                damaged,
                "mesh pairs linked before the title from PSO manifest"
            );
        }
    }
    let first: Vec<&str> = first_owned.iter().map(String::as_str).collect();
    let required: HashSet<&str> = manifest.iter().map(String::as_str).collect();
    let (files, sizes): (Vec<_>, Vec<_>) =
        select_with_required(dated.collect(), &first, &required)
            .into_iter()
            .unzip();
    if files.is_empty() {
        return;
    }
    let started = Instant::now();
    let workers = cores().min(files.len());
    let (jobs, eta) = TranslationEta::plan(&sizes, workers, |i| {
        shaders::read_kept(&files[i]).is_some_and(|container| shaders::cached(&container))
    });
    PROGRESS.start(1, files.len(), Some(eta));
    // Only those a run bound (first-binds + optional PSO manifest): a run makes a few hundred
    // compute pipelines of some 2,700 compute shaders it registers, and the others cost about 1 s
    // of Metal's compiler each.
    let bound: HashSet<&str> = first.iter().copied().collect();
    let ([cached_ok, translated, refused, damaged, cached_refused], compute) =
        translate(&files, workers, true, &PROGRESS, Some(&bound), &jobs);
    tracing::info!(
        containers = files.len(),
        cached = cached_ok + cached_refused,
        cached_refused,
        translated,
        refused,
        damaged,
        secs = started.elapsed().as_secs(),
        "shaders translated before the title"
    );
    let msc_stats = shaders::compute_msc_cache_stats(&compute);
    let archive_warm = pipeline_archive_is_warm();
    // `pipeline_archive_is_warm()` checks shard byte size, not per-shader archive membership, so
    // `all_archive_verified` is false: always run `prepare_compute` to prove every bound compute
    // PSO hits the archive (or compile any missing ones) before the title starts.
    let skip = should_skip_compute_prewarm(
        !manifest.is_empty(),
        archive_warm,
        msc_stats.all_cached(),
        false,
    );
    tracing::info!(
        manifest = manifest.len(),
        compute = compute.len(),
        archive_warm,
        msc_hits = msc_stats.hits,
        msc_misses = msc_stats.misses,
        msc_unsupported = msc_stats.unsupported,
        converter_ready = msc_stats.converter_ready,
        skip,
        "compute prewarm readiness before the title"
    );
    if skip {
        *PROGRESS.since.lock().unwrap_or_else(|e| e.into_inner()) = None;
        return;
    }
    let compiling = Instant::now();
    let shaders = compute.len();
    PROGRESS.start(2, shaders, None);
    let p = baremetal_gpu::native::prepare_compute(compute, &PROGRESS.done);
    *PROGRESS.since.lock().unwrap_or_else(|e| e.into_inner()) = None;
    tracing::info!(
        shaders,
        made = p.made,
        unsupported = p.unsupported,
        failed = p.failed,
        conversions_hit = p.conversions_hit,
        conversions_miss = p.conversions_miss,
        archive_hit = p.archive_hit,
        archive_miss = p.archive_miss,
        secs = compiling.elapsed().as_secs(),
        total_secs = started.elapsed().as_secs(),
        "compute pipelines made before the title; starting it"
    );
}

/// Offline replay of a `BAREMETAL_PSO_MANIFEST` file: translate missing kept containers, compile
/// every recorded compute / render / mesh entry into the Metal pipeline archive, flush to disk.
pub fn manifest(path: &std::path::Path, jobs: Option<usize>) -> anyhow::Result<()> {
    let started = Instant::now();
    let dir = baremetal_core::Config::load()?.cache_subdir("native-shaders")?;
    let Some(_cache) = baremetal_gpu::shader_cache::use_native_cache(dir.clone()) else {
        anyhow::bail!("no native shader cache in {}", dir.display());
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!(
                "manifest entries=0, shaders_translated=0, metal_psos_archived=0, elapsed={:.1}s",
                started.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let entries = parse_pso_manifest_entries(&text);
    if entries.is_empty() {
        println!(
            "manifest entries=0, shaders_translated=0, metal_psos_archived=0, elapsed={:.1}s",
            started.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let mut want: HashSet<String> = HashSet::new();
    for e in &entries {
        want.extend(e.stages.iter().map(|s| s.hash.clone()));
    }
    let kept: Vec<PathBuf> = shaders::kept()
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| want.contains(n))
        })
        .collect();
    let threads = jobs.unwrap_or_else(cores).clamp(1, kept.len().max(1));
    let progress = Progress::new();
    let (jobs_plan, eta) = TranslationEta::plan(&vec![1024u64; kept.len()], threads, |i| {
        shaders::read_kept(&kept[i]).is_some_and(|c| shaders::cached(&c))
    });
    progress.start(1, kept.len(), Some(eta));
    let bound: HashSet<&str> = want.iter().map(String::as_str).collect();
    let ([_cached_ok, translated, _refused, _damaged, _cached_refused], _compute) =
        translate(&kept, threads, true, &progress, Some(&bound), &jobs_plan);

    let containers: std::collections::HashMap<String, PathBuf> = shaders::kept()
        .into_iter()
        .filter_map(|p| {
            let name = p.file_name()?.to_str()?.to_owned();
            want.contains(&name).then_some((name, p))
        })
        .collect();

    let existing_pairs: Vec<_> = shaders::linked_pairs()
        .into_iter()
        .filter(|(mesh, pixel)| {
            fn name(p: &PathBuf) -> Option<&str> {
                p.file_name().and_then(|n| n.to_str())
            }
            name(mesh).is_some_and(|h| want.contains(h))
                || pixel.as_ref().and_then(name).is_some_and(|h| want.contains(h))
        })
        .collect();
    let pairs = merge_unique_pairs(existing_pairs, manifest_mesh_pairs(&entries, &containers));
    if !pairs.is_empty() {
        let _ = link(&pairs, threads.min(pairs.len()).max(1));
    }

    let (conv_h0, conv_m0, arch_h0, arch_m0) = shaders::metal_cache_counts();

    // One Offline → one MTLBinaryArchive run. `--jobs N` used to open N Offlines (each a separate
    // archive run × timed flushes → 24+ shards), which filled the 64-file cap and evicted 66–178 MiB
    // warm archives on the next game open (v412). Translation above still uses `threads`.
    let mut offline = baremetal_gpu::native::offline::Offline::new()
        .map_err(|e| anyhow::anyhow!("offline Metal host for manifest prewarm: {e}"))?;
    let mut stats = baremetal_gpu::native::pipeline_manifest::ReplayStats::default();
    for entry in &entries {
        let mut load = |hash: &str| -> Option<Vec<u8>> {
            containers.get(hash).and_then(|p| shaders::read_kept(p))
        };
        match offline.replay_entry(entry, &mut load, &mut stats) {
            Ok(_) => {}
            Err(e) => {
                eprintln!(
                    "manifest replay {}: {e}",
                    entry.primary_hash().unwrap_or("?")
                );
            }
        }
    }
    drop(offline);

    let left = baremetal_gpu::save_pipeline_archives(Duration::from_secs(120));
    if left > 0 {
        eprintln!("metal: {left} pipelines still queued after manifest prewarm flush");
        stats.waiting += left;
    }
    let (conv_h1, conv_m1, arch_h1, arch_m1) = shaders::metal_cache_counts();
    println!(
        "manifest entries={}, shaders_translated={}, metal_psos_archived={}, msc_hit={}, msc_miss={}, archive_hit={}, archive_miss={}, missing={}, unsupported={}, failed={}, translation={}, linking={}, compilation={}, waiting={}, elapsed={:.1}s",
        entries.len(),
        translated,
        stats.archived,
        conv_h1.saturating_sub(conv_h0),
        conv_m1.saturating_sub(conv_m0),
        arch_h1.saturating_sub(arch_h0),
        arch_m1.saturating_sub(arch_m0),
        stats.missing,
        stats.unsupported,
        stats.failed,
        stats.translation,
        stats.linking,
        stats.compilation,
        stats.waiting,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Offline prewarm of every kept compute shader (`HwStage::Cs`) in `native-shaders/containers/`:
/// translates all CS containers in parallel, compiles them into the Metal binary archive, and
/// flushes the archive to disk.
pub fn all_compute(jobs: Option<usize>) -> anyhow::Result<()> {
    let started = Instant::now();
    let dir = baremetal_core::Config::load()?.cache_subdir("native-shaders")?;
    let Some(_cache) = baremetal_gpu::shader_cache::use_native_cache(dir.clone()) else {
        anyhow::bail!("no native shader cache in {}", dir.display());
    };
    let all_files = shaders::kept();
    let threads = jobs.unwrap_or_else(cores).clamp(1, all_files.len().max(1));
    let cs_files = discover_compute_containers(&all_files, threads);
    let total = cs_files.len();
    if total == 0 {
        println!(
            "all-compute total=0, archived=0, unsupported=0, failed=0, msc_hit=0, msc_miss=0, archive_hit=0, archive_miss=0, elapsed={:.1}s",
            started.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let cs_names: Vec<String> = cs_files
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .collect();
    let bound: HashSet<&str> = cs_names.iter().map(String::as_str).collect();
    let sizes: Vec<u64> = cs_files
        .iter()
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(1024))
        .collect();
    let translate_threads = jobs.unwrap_or_else(cores).clamp(1, total);
    let progress = Progress::new();
    let (jobs_plan, eta) = TranslationEta::plan(&sizes, translate_threads, |i| {
        shaders::read_kept(&cs_files[i]).is_some_and(|c| shaders::cached(&c))
    });
    progress.start(1, total, Some(eta));
    let ([_cached_ok, _translated, refused, damaged, cached_refused], compute) = translate(
        &cs_files,
        translate_threads,
        true,
        &progress,
        Some(&bound),
        &jobs_plan,
    );
    let translate_failed = refused + cached_refused + damaged;

    let (conv_h0, conv_m0, arch_h0, arch_m0) = shaders::metal_cache_counts();
    progress.start(2, compute.len(), None);
    let prepared = baremetal_gpu::native::prepare_compute(compute, &progress.done);
    let mut recovered = 0usize;
    if !prepared.failed_names.is_empty() {
        let by_name: std::collections::HashMap<String, &PathBuf> = cs_files
            .iter()
            .filter_map(|p| Some((p.file_name()?.to_str()?.to_owned(), p)))
            .collect();
        if let Ok(mut offline) = baremetal_gpu::native::offline::Offline::new() {
            for label in &prepared.failed_names {
                let Some(hash) = label.strip_prefix("compute ") else {
                    continue;
                };
                if let Some(path) = by_name.get(hash)
                    && let Some(bytes) = shaders::read_kept(path)
                    && offline.compute(&bytes, label).is_ok()
                {
                    recovered += 1;
                }
            }
        }
    }
    let left = baremetal_gpu::save_pipeline_archives(Duration::from_secs(120));
    if left > 0 {
        eprintln!("metal: {left} pipelines still queued after all-compute prewarm flush");
    }
    let (conv_h1, conv_m1, arch_h1, arch_m1) = shaders::metal_cache_counts();
    let archived = (prepared.made + recovered).saturating_sub(left);
    let failed = translate_failed + prepared.failed.saturating_sub(recovered);
    println!(
        "all-compute total={total}, archived={archived}, unsupported={}, failed={failed}, msc_hit={}, msc_miss={}, archive_hit={}, archive_miss={}, elapsed={:.1}s",
        prepared.unsupported,
        conv_h1.saturating_sub(conv_h0),
        conv_m1.saturating_sub(conv_m0),
        arch_h1.saturating_sub(arch_h0),
        arch_m1.saturating_sub(arch_m0),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Translates the kept containers in `files` on `threads` workers, counting each in `progress`.
/// Returns cached, newly translated, newly refused, damaged and cached refusals. When given the
/// first binds, reads cache entries and retains translations only for compute shaders a run bound.
/// The translation-only command counts all cache hits together without reading the entries.
fn translate(
    files: &[PathBuf],
    threads: usize,
    log: bool,
    progress: &Progress,
    first_binds: Option<&HashSet<&str>>,
    jobs: &[TranslationJob],
) -> ([usize; 5], Vec<(String, HostShader)>) {
    let counts = [const { AtomicUsize::new(0) }; 5];
    let next = AtomicUsize::new(0);
    let kept = Mutex::new(Vec::new());
    let started = Instant::now();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.clamp(1, files.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let job = jobs.get(index);
                        let Some(file) = files.get(job.map_or(index, |job| job.index)) else {
                            break;
                        };
                        let measurement = job.map(|job| (*job, Instant::now()));
                        let k = match shaders::read_kept(file) {
                            None => 3,
                            Some(container) => {
                                if first_binds.is_none() && shaders::cached(&container) {
                                    0
                                } else {
                                    let (translation, cached) =
                                        shaders::translate_with_cache_status(&container);
                                    match translation {
                                        Ok(h) => {
                                            if h.stage == HwStage::Cs
                                                && let Some(name) = file.file_name().and_then(|n| n.to_str())
                                                && first_binds.is_some_and(|bound| bound.contains(name))
                                            {
                                                kept.lock()
                                                    .unwrap_or_else(|e| e.into_inner())
                                                    .push((format!("compute {name}"), h));
                                            }
                                            usize::from(!cached)
                                        }
                                        Err(_) if cached => 4,
                                        Err(_) => 2,
                                    }
                                }
                            }
                        };
                        counts[k].fetch_add(1, Ordering::Relaxed);
                        if k >= 2 {
                            progress.refused.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some((job, started)) = measurement {
                            let elapsed = started.elapsed();
                            if let Some(eta) = progress
                                .translation
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .as_mut()
                            {
                                eta.complete(job, (k != 3).then_some(matches!(k, 0 | 4)), elapsed);
                            }
                        }
                        progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        // A line every 10 s: a cold cache takes minutes.
        let mut shown = Instant::now();
        while log && !workers.iter().all(|w| w.is_finished()) {
            std::thread::sleep(Duration::from_millis(100));
            if shown.elapsed() >= Duration::from_secs(10) {
                shown = Instant::now();
                let done: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
                eprintln!(
                    "{done} of {} containers, {:.0} s",
                    files.len(),
                    started.elapsed().as_secs_f64()
                );
            }
        }
    });
    (
        counts.map(AtomicUsize::into_inner),
        kept.into_inner().unwrap_or_else(|e| e.into_inner()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pso_manifest_keeps_unique_shader_hashes() {
        let text = "\
# comment
compute b4101c1d5cf8a990
mesh c5687f9ec96848e8 3847458f4cebb0ba color=[Rgba8Unorm] depth=Some(D32Float)
render 43cfb5b69105e332 0ce887704e52e51d
compute b4101c1d5cf8a990
skip-this
";
        assert_eq!(
            parse_pso_manifest(text),
            [
                "b4101c1d5cf8a990",
                "c5687f9ec96848e8",
                "3847458f4cebb0ba",
                "43cfb5b69105e332",
                "0ce887704e52e51d",
            ]
        );
    }

    #[test]
    fn parse_pso_manifest_entries_dedupes_and_keeps_descriptor_metadata() {
        use baremetal_gpu::native::pipeline_manifest::{ManifestExactness, ManifestKind};
        let text = "\
# comment
compute B4101C1D5CF8A990
mesh c5687f9ec96848e8 3847458f4cebb0ba color=[Rgba8UnormSrgb, Rgba8Unorm] depth=Some(D32FloatS8)
mesh 02df3d73364d5969 color=[] depth=Some(D32FloatS8)
render 43cfb5b69105e332 0ce887704e52e51d color=[Rgba8Unorm] depth=None
compute b4101c1d5cf8a990
render 43cfb5b69105e332 0ce887704e52e51d color=[Rgba8Unorm] depth=None
";
        let entries = parse_pso_manifest_entries(text);
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].kind, ManifestKind::Compute);
        assert_eq!(entries[0].exactness, ManifestExactness::Legacy);
        assert_eq!(entries[0].primary_hash(), Some("b4101c1d5cf8a990"));
        assert_eq!(entries[1].kind, ManifestKind::Mesh);
        assert_eq!(
            format!("{:?}", entries[1].color),
            "Some([Rgba8UnormSrgb, Rgba8Unorm])"
        );
        assert_eq!(format!("{:?}", entries[1].depth), "Some(Some(D32FloatS8))");
        assert_eq!(format!("{:?}", entries[2].color), "Some([])");
        assert_eq!(format!("{:?}", entries[2].depth), "Some(Some(D32FloatS8))");
        assert_eq!(entries[3].kind, ManifestKind::Render);
        assert_eq!(format!("{:?}", entries[3].depth), "Some(None)");
        let dual = "\
mesh aabbccddeeff0011 color=[] depth=Some(D32FloatS8)
mesh aabbccddeeff0011 color=[Rgba8Unorm] depth=None
mesh aabbccddeeff0011 color=[] depth=Some(D32FloatS8)
";
        assert_eq!(parse_pso_manifest_entries(dual).len(), 2);
        assert!(parse_pso_manifest_entries("").is_empty());
        assert!(parse_pso_manifest_entries("# only\n\nskip\n").is_empty());
    }

    #[test]
    fn missing_manifest_env_yields_no_hashes() {
        // Unset / empty / "0" / missing file all return an empty list (never fatal).
        assert!(parse_pso_manifest("").is_empty());
        assert!(parse_pso_manifest_entries("not-a-kind deadbeefdeadbeef").is_empty());
    }

    #[test]
    fn archive_warm_detects_substantial_shards_not_only_256_mib() {
        const MIB: u64 = 1024 * 1024;
        assert!(!archive_sizes_are_warm(&[]));
        assert!(!archive_sizes_are_warm(&[4 * MIB; 10]), "tiny fragments alone are cold");
        assert!(archive_sizes_are_warm(&[32 * MIB]), "one 32 MiB prewarm shard is warm");
        assert!(archive_sizes_are_warm(&[100 * MIB, MIB, MIB]));
        assert!(
            archive_sizes_are_warm(&[8 * MIB; 32]),
            "256 MiB total across smaller shards is warm"
        );
        assert!(!archive_sizes_are_warm(&[8 * MIB; 31]));
    }

    #[test]
    fn compute_prewarm_does_not_skip_when_msc_or_archive_entries_are_missing() {
        assert!(should_skip_compute_prewarm(true, true, true, true));
        assert!(
            !should_skip_compute_prewarm(true, true, true, false),
            "warm archive size alone must not skip prepare_compute when archive membership is unverified"
        );
        assert!(
            !should_skip_compute_prewarm(true, true, false, true),
            "warm archive must not skip prepare_compute when a compute shader is missing from MSC cache"
        );
        assert!(!should_skip_compute_prewarm(true, false, true, true));
        assert!(!should_skip_compute_prewarm(false, true, true, true));
    }

    #[test]
    fn select_with_required_keeps_old_manifest_containers_and_preserves_order() {
        let now = SystemTime::now();
        let hour = Duration::from_secs(3600);
        let file =
            |name: &str, age: u32| (PathBuf::from("kept").join(name), now - hour * age, 1024);
        let files = vec![
            file("00000000000000dd", 0),
            file("00000000000000aa", 1),
            // 30 hours old: dropped without manifest, kept when explicitly required by manifest.
            file("00000000000000ee", 30),
        ];
        let required: HashSet<&str> = ["00000000000000ee"].into_iter().collect();
        let names: Vec<String> = select_with_required(
            files,
            &["00000000000000ee", "00000000000000aa"],
            &required,
        )
        .iter()
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            names,
            ["00000000000000ee", "00000000000000aa", "00000000000000dd"]
        );
    }

    #[test]
    fn manifest_mesh_pairs_extracts_unique_pairs_and_skips_missing_required_pixel() {
        let text = "\
v2 mesh stages=mesh:aaaaaaaaaaaaaaaa,pixel:bbbbbbbbbbbbbbbb rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=Some(D32Float)
v2 mesh stages=mesh:aaaaaaaaaaaaaaaa,pixel:bbbbbbbbbbbbbbbb rect=0 one=0 exact=1 color=[Rgba16Float] depth=None
v2 mesh stages=mesh:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1 color=[] depth=Some(D32Float)
v2 mesh stages=mesh:aaaaaaaaaaaaaaaa,pixel:cccccccccccccccc rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=None
v2 compute stages=compute:dddddddddddddddd rect=0 one=0 exact=1
";
        let entries = parse_pso_manifest_entries(text);
        let containers: std::collections::HashMap<String, PathBuf> = [
            ("aaaaaaaaaaaaaaaa".into(), PathBuf::from("k/aaaaaaaaaaaaaaaa")),
            ("bbbbbbbbbbbbbbbb".into(), PathBuf::from("k/bbbbbbbbbbbbbbbb")),
            ("dddddddddddddddd".into(), PathBuf::from("k/dddddddddddddddd")),
        ]
        .into_iter()
        .collect();
        let pairs = manifest_mesh_pairs(&entries, &containers);
        assert_eq!(
            pairs,
            vec![
                (
                    PathBuf::from("k/aaaaaaaaaaaaaaaa"),
                    Some(PathBuf::from("k/bbbbbbbbbbbbbbbb"))
                ),
                (PathBuf::from("k/aaaaaaaaaaaaaaaa"), None),
            ]
        );
        // Merging with an already-known pair keeps deduplication exact.
        let merged = merge_unique_pairs(
            vec![(
                PathBuf::from("k/aaaaaaaaaaaaaaaa"),
                Some(PathBuf::from("k/bbbbbbbbbbbbbbbb")),
            )],
            pairs,
        );
        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn is_compute_container_identifies_cs_only() {
        let ps_code: Vec<u8> = [0x7E00_0281u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let ps = baremetal_shader::emit::graphics::container(
            baremetal_shader::HwStage::Ps,
            &ps_code,
            &[0; 0x10],
        )
        .unwrap();
        assert!(!is_compute_container(&ps));
        assert!(!is_compute_container(b"not a container"));

        let words = |values: &[u32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let packet = words(&[0, 0, 0, 32 | 1 << 16, 1 | 1 << 20, 1, 0]);
        let code = words(&[0xbf81_0000]);
        let meta = words(&[0x403, 4, 1, 0, 0, 0x440]);
        let mut part = vec![0; 64];
        for (i, (kind, data)) in [(0, packet), (6, code), (7, meta)].into_iter().enumerate() {
            let start = part.len().next_multiple_of(16);
            let entry = words(&[kind, start as u32, data.len() as u32, 0]);
            part[16 * (i + 1)..16 * (i + 2)].copy_from_slice(&entry);
            part.resize(start, 0);
            part.extend(data);
        }
        let header = words(&[u32::from_le_bytes(*b"FSPX"), 1, 3, part.len() as u32]);
        part[..16].copy_from_slice(&header);
        let cs = baremetal_shader::dxbc::build(&[(baremetal_shader::FourCC::ACCC, &part)]);
        assert!(is_compute_container(&cs));
    }

    #[test]
    fn manifest_entries_cover_compute_render_and_mesh_descriptors() {
        use baremetal_gpu::native::pipeline_manifest::ManifestKind;
        let text = "\
compute aaaaaaaaaaaaaaaa
render bbbbbbbbbbbbbbbb cccccccccccccccc color=[Rgba8Unorm] depth=None
mesh dddddddddddddddd eeeeeeeeeeeeeeee color=[] depth=Some(D32Float)
mesh dddddddddddddddd eeeeeeeeeeeeeeee color=[Rgba8Unorm] depth=None
";
        let entries = parse_pso_manifest_entries(text);
        assert_eq!(entries.len(), 4, "each RT descriptor stays a distinct prewarm job");
        assert!(entries.iter().any(|e| e.kind == ManifestKind::Compute));
        assert!(entries.iter().any(|e| e.kind == ManifestKind::Render));
        assert_eq!(
            entries.iter().filter(|e| e.kind == ManifestKind::Mesh).count(),
            2
        );
    }

    #[test]
    fn manifest_rt_debug_names_parse_to_live_format_keys() {
        use baremetal_gpu::native::offline::Offline;
        let entry = &parse_pso_manifest_entries(
            "render aabbccddeeff0011 1122334455667788 color=[Rgba8UnormSrgb, Rgba16Float] depth=Some(D32FloatS8)\n",
        )[0];
        let color = entry.color.as_ref().unwrap();
        assert_eq!(color.len(), 2);
        assert_eq!(format!("{:?}", color[0]), "Rgba8UnormSrgb");
        assert_eq!(format!("{:?}", color[1]), "Rgba16Float");
        assert_eq!(format!("{:?}", entry.depth), "Some(Some(D32FloatS8))");
        assert!(Offline::format_from_debug_name("Rgba8UnormSrgb").is_some());
        assert_eq!(Offline::format_from_debug_name("NotAFormat"), None);
        assert_ne!(
            format!("{:?}", (vec!["Rgba8Unorm"], Some("D32Float"))),
            format!("{:?}", (color, Some("D32FloatS8"))),
            "prewarm must not archive under stand-in RT formats"
        );
    }

    #[test]
    fn v2_manifest_keeps_stage_roles_and_rect_mode() {
        use baremetal_gpu::native::pipeline_manifest::ManifestExactness;
        let text = "v2 render stages=vertex:aaaaaaaaaaaaaaaa,pixel:bbbbbbbbbbbbbbbb rect=1 one=0 exact=1 color=[Rgba8Unorm] depth=None\n";
        let entries = parse_pso_manifest_entries(text);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].exactness, ManifestExactness::ExactV2);
        assert!(entries[0].rect);
        assert!(!entries[0].one_rect);
        assert_eq!(entries[0].stages[0].role, "vertex");
        assert_eq!(entries[0].stages[1].role, "pixel");
        assert!(entries[0].requires_pixel());
    }

    #[test]
    fn missing_required_pixel_fails_closed_in_replay_stats() {
        use baremetal_gpu::native::pipeline_manifest::{
            ManifestExactness, ManifestKind, PipelineManifestKey, ReplayStats, StageRef,
        };
        let entry = PipelineManifestKey {
            exactness: ManifestExactness::ExactV2,
            kind: ManifestKind::Render,
            stages: vec![
                StageRef {
                    role: "vertex".into(),
                    hash: "aaaaaaaaaaaaaaaa".into(),
                },
                StageRef {
                    role: "pixel".into(),
                    hash: "bbbbbbbbbbbbbbbb".into(),
                },
            ],
            color: None,
            depth: Some(None),
            rect: false,
            one_rect: false,
            thread_counts: false,
            graphics: None,
        };
        assert!(entry.requires_pixel());
        let mut stats = ReplayStats::default();
        stats.missing += 1;
        assert_eq!(stats.archived, 0);
        assert_eq!(stats.missing, 1);
    }

    /// A container a run kept is, after the warm-up, where the run looks for
    /// its translation; a second warm-up finds it there, and a damaged file
    /// is counted, not translated.
    #[test]
    fn the_warm_up_translates_what_a_run_kept() {
        let dir = std::env::temp_dir().join(format!("baremetal-warm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let build_dir =
            baremetal_gpu::shader_cache::use_native_cache(dir.clone()).expect("a cache folder");

        // A synthetic pixel program: v_mov_b32 v0, 1; an export; s_endpgm.
        let code: Vec<u8> = [0x7E00_0281u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let container = baremetal_shader::emit::graphics::container(
            baremetal_shader::HwStage::Ps,
            &code,
            &[0; 0x10],
        )
        .unwrap();
        assert!(shaders::kept().is_empty());
        shaders::keep(&container);
        let unsupported = b"not a shader container";
        shaders::keep(unsupported);
        std::fs::write(
            dir.join("containers").join("00000000000000aa"),
            b"cut short",
        )
        .unwrap();
        let files = shaders::kept();
        assert_eq!(files.len(), 3);

        assert!(!shaders::cached(&container));
        let progress = Progress::new();
        let no_first_binds = HashSet::new();
        let (jobs, eta) = TranslationEta::plan(&[1024; 3], 2, |_| false);
        progress.start(1, files.len(), Some(eta));
        let (counts, compute) = translate(&files, 2, false, &progress, Some(&no_first_binds), &jobs);
        assert_eq!(counts, [0, 1, 1, 1, 0]);
        assert!(compute.is_empty(), "a pixel shader");
        assert_eq!(
            progress.done.load(Ordering::Relaxed),
            3,
            "every file counts once"
        );
        assert_eq!(
            progress
                .translation
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .seconds(),
            Some(0)
        );
        assert!(
            shaders::cached(&container),
            "where a run's `translate` looks"
        );
        let (jobs, eta) = TranslationEta::plan(&[1024; 3], 2, |_| true);
        progress.start(1, files.len(), Some(eta));
        assert_eq!(
            translate(&files, 2, false, &progress, Some(&no_first_binds), &jobs).0,
            [1, 0, 0, 1, 1],
            "the next startup finds both the translation and the refusal"
        );
        assert_eq!(
            progress
                .translation
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .cached
                .samples,
            2,
            "reusing a refusal is a cache hit for the ETA"
        );
        assert_eq!(
            translate(&files, 2, false, &progress, None, &[]).0,
            [2, 0, 0, 1, 0]
        );
        let entries = walkdir::WalkDir::new(build_dir.join("translated"))
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_file())
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 2);
        for entry in entries {
            std::fs::write(entry.path(), b"cut short").unwrap();
        }
        assert!(shaders::cached(&container) && shaders::cached(unsupported));
        assert_eq!(
            translate(&files, 2, false, &progress, Some(&no_first_binds), &[]).0,
            [0, 1, 1, 1, 0],
            "unreadable entries require fresh translations or refusals"
        );
        assert_eq!(
            translate(&files, 2, false, &progress, Some(&no_first_binds), &[]).0,
            [1, 0, 0, 1, 1]
        );

        // A pair a run linked: a pixel program in the mesh's place, so the link is refused, and
        // the refusal is cached like a link; one whose container is gone is counted as damaged.
        let name = &blake3::hash(&container).to_hex()[..16];
        let pairs = dir.join("linked-pairs");
        std::fs::create_dir_all(&pairs).unwrap();
        std::fs::write(pairs.join(format!("{name}-none")), b"").unwrap();
        std::fs::write(pairs.join(format!("{name}-00000000000000bb")), b"").unwrap();
        std::fs::write(pairs.join("not-a-pair"), b"").unwrap();
        let found = shaders::linked_pairs();
        assert_eq!(found.len(), 2);
        assert_eq!(link(&found, 2), [0, 0, 1, 1]);
        assert_eq!(
            link(&found, 2),
            [1, 0, 0, 1],
            "the second warm-up finds it cached"
        );

        // A minimal compute shader with a 32x1x1 group and s_endpgm.
        let words = |values: &[u32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let packet = words(&[0, 0, 0, 32 | 1 << 16, 1 | 1 << 20, 1, 0]);
        let code = words(&[0xbf81_0000]);
        let meta = words(&[0x403, 4, 1, 0, 0, 0x440]);
        let mut part = vec![0; 64];
        for (i, (kind, data)) in [(0, packet), (6, code), (7, meta)].into_iter().enumerate() {
            let start = part.len().next_multiple_of(16);
            let entry = words(&[kind, start as u32, data.len() as u32, 0]);
            part[16 * (i + 1)..16 * (i + 2)].copy_from_slice(&entry);
            part.resize(start, 0);
            part.extend(data);
        }
        let header = words(&[u32::from_le_bytes(*b"FSPX"), 1, 3, part.len() as u32]);
        part[..16].copy_from_slice(&header);
        let cs = baremetal_shader::dxbc::build(&[(baremetal_shader::FourCC::ACCC, &part)]);
        shaders::keep(&cs);
        let hash = blake3::hash(&cs).to_hex();
        let name = &hash[..16];
        let files = [dir.join("containers").join(name)];
        let (counts, compute) = translate(&files, 1, false, &progress, Some(&no_first_binds), &[]);
        assert_eq!(counts, [0, 1, 0, 0, 0], "unbound compute still warms the cache");
        assert!(compute.is_empty(), "no DXIL retained for an unbound compute shader");
        let first_binds = HashSet::from([name]);
        let (counts, compute) = translate(&files, 1, false, &progress, Some(&first_binds), &[]);
        assert_eq!(counts, [1, 0, 0, 0, 0]);
        assert_eq!(compute.len(), 1);
        assert_eq!(compute[0].0, format!("compute {name}"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The last runs' containers only (dated by their use), the list of first binds first and in
    /// its order, then the rest by name.
    #[test]
    fn the_last_runs_containers_go_first_binds_first() {
        let now = SystemTime::now();
        let hour = Duration::from_secs(3600);
        let file =
            |name: &str, age: u32| (PathBuf::from("kept").join(name), now - hour * age, 1024);
        let files = vec![
            file("00000000000000dd", 0),
            file("00000000000000aa", 1),
            file("00000000000000cc", 5),
            file("00000000000000bb", 2),
            // An older host's set, used a day before the last run.
            file("00000000000000ee", 30),
        ];
        let names: Vec<String> = select(
            files,
            &["00000000000000cc", "00000000000000ee", "00000000000000bb"],
        )
        .iter()
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            names,
            [
                "00000000000000cc",
                "00000000000000bb",
                "00000000000000aa",
                "00000000000000dd"
            ]
        );
        assert!(select(Vec::new(), &[]).is_empty());
        // The span counts from the newest container, not from now: a week off changes nothing.
        let week = vec![
            file("00000000000000aa", 24 * 7),
            file("00000000000000bb", 24 * 7 + 1),
        ];
        assert_eq!(select(week, &[]).len(), 2);
    }

    #[test]
    fn shader_eta_tracks_this_machines_measured_translation_speed() {
        let mut sizes = vec![8 * 1024; 33];
        sizes.extend([120 * 1024; 33]);
        let estimate = |slow_time_ms, fast_time_ms| {
            let (jobs, mut eta) = TranslationEta::plan(&sizes, 2, |_| false);
            assert!(jobs[0].index >= 33 && jobs[1].index < 33);
            eta.complete(jobs[1], Some(false), Duration::from_millis(fast_time_ms));
            let easy_outlier = *jobs
                .iter()
                .find(|job| job.index >= 33 && !job.representative)
                .unwrap();
            eta.complete(
                easy_outlier,
                Some(false),
                Duration::from_millis(fast_time_ms),
            );
            assert_eq!(
                eta.seconds(),
                None,
                "the cheap completion cannot predict heavy shaders"
            );
            eta.complete(jobs[0], Some(false), Duration::from_millis(slow_time_ms));
            eta.seconds()
        };
        assert_eq!(estimate(9000, 1000), Some(156));
        assert_eq!(estimate(4500, 500), Some(78));
    }

    #[test]
    fn shader_eta_samples_cached_and_uncached_work_across_the_queue() {
        let sizes = vec![120 * 1024; 64];
        let (jobs, mut eta) = TranslationEta::plan(&sizes, 8, |i| i < 32);
        let representative = jobs[0];
        assert!(
            representative.index >= 32,
            "a cache hit would not calibrate translation"
        );
        assert!(
            jobs[4..]
                .windows(2)
                .all(|pair| pair[0].index < pair[1].index)
        );
        eta.complete(representative, Some(false), Duration::from_secs(2));
        eta.complete(jobs[4], Some(true), Duration::from_millis(10));
        assert_eq!(eta.seconds(), Some(8));

        let (jobs, mut warm) = TranslationEta::plan(&sizes, 8, |_| true);
        assert_eq!(jobs[0].index, 0, "no work to bring forward on a warm cache");
        warm.complete(jobs[0], Some(true), Duration::from_millis(10));
        assert_eq!(warm.seconds(), Some(1));
    }

    #[test]
    fn early_cache_hits_leave_the_remaining_misses_in_the_estimate() {
        let (jobs, mut eta) = TranslationEta::plan(&[120 * 1024; 128], 8, |i| i < 16 || i >= 32);
        let first_miss = jobs[0];
        assert!((16..32).contains(&first_miss.index));
        eta.complete(first_miss, Some(false), Duration::from_secs(30));
        for job in jobs.into_iter().filter(|job| job.index < 16) {
            eta.complete(job, Some(true), Duration::from_millis(1));
        }
        assert_eq!(
            eta.seconds(),
            Some(57),
            "15 remaining misses at 30 s on eight workers"
        );
    }

    #[test]
    fn ordinary_timings_can_provisionally_estimate_before_the_probes_finish() {
        let (jobs, mut eta) = TranslationEta::plan(&[120 * 1024; 32], 4, |_| false);
        let mut ordinary = jobs.iter().copied().filter(|job| !job.representative);
        eta.complete(
            ordinary.next().unwrap(),
            Some(false),
            Duration::from_secs(2),
        );
        assert_eq!(eta.seconds(), None);
        eta.complete(
            ordinary.next().unwrap(),
            Some(false),
            Duration::from_secs(2),
        );
        assert_eq!(eta.seconds(), Some(15));
        eta.complete(jobs[0], Some(false), Duration::from_secs(4));
        assert_eq!(
            eta.seconds(),
            Some(29),
            "prefer the representative timing once available"
        );
    }

    #[test]
    fn progress_counts_shows_refusals_and_a_time_left() {
        let secs = Duration::from_secs;
        assert_eq!(progress_text(0, 0, 0, 0, None), None);
        assert_eq!(compute_eta(10, 1000, secs(1), None), None);
        for (seconds, expected) in [
            (59, "59 s"),
            (60, "1 min 00 s"),
            (530, "8 min 50 s"),
            (1426, "23 min 46 s"),
        ] {
            for step in [1, 2] {
                assert!(
                    progress_text(step, 1, 2, 0, Some(seconds))
                        .unwrap()
                        .0
                        .ends_with(&format!("about {expected} left"))
                );
            }
        }
        assert_eq!(
            progress_text(1, 250, 1000, 3, Some(30)).unwrap(),
            (
                "Preparing shaders: 250 / 1000, 3 refused, about 30 s left".to_owned(),
                0.25
            )
        );
        assert_eq!(
            compute_eta(3500, 23500, secs(120), Some((3000, secs(20)))),
            Some(134)
        );
        for recent in [Some((100, secs(5))), Some((0, secs(30)))] {
            assert_eq!(compute_eta(250, 1000, secs(10), recent), Some(30));
        }
        assert_eq!(
            progress_text(2, 40, 40, 0, None).unwrap(),
            ("Compiling compute pipelines: 40 / 40".to_owned(), 1.0)
        );
        assert_eq!(
            progress_text(2, 0, 0, 0, None).unwrap().1,
            1.0,
            "nothing to compile is done"
        );
        // A running count shown with the step it belongs to.
        let p = Progress::new();
        assert_eq!(p.shown(), None, "not started");
        let (_, eta) = TranslationEta::plan(&[1024; 4], 2, |_| false);
        p.start(1, 4, Some(eta));
        p.done.fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            p.shown().unwrap().0,
            "Preparing shaders: 1 / 4, estimating time"
        );
        p.done.store(2, Ordering::Relaxed);
        assert_eq!(
            p.shown().unwrap().0,
            "Preparing shaders: 2 / 4, finishing last shaders"
        );
        p.start(2, 2, None);
        assert_eq!(p.shown().unwrap().0, "Compiling compute pipelines: 0 / 2");
    }
}
