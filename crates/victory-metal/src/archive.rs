//! Compiled pipeline states in sharded `MTLBinaryArchive` files.
//!
//! Default: same folder as the Metal library cache (`disk::use_dir`). Opt-in dedicated folder:
//! `VICTORY_PIPELINE_ARCHIVE=<dir>` (per GPU name + `kern.osversion`). `=check` tries the archive
//! then still compiles and fails closed if the archive hit disagrees with a successful compile.
//! Johnny 87102a0: immutable `list` of read archives (no lock on lookup) plus a background
//! write archive capped at 32 MiB per shard. A miss compiles then queues an add; serialize
//! runs on the archive worker. `VICTORY_PIPE_ASYNC=1` uses Metal async PSO creates, utility-QoS
//! coalesced serialize, and warm archive open at `Metal::new` (`=check` fail-closed).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSCopying, NSError, NSString, NSURL};
use objc2_metal::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const SAVE_EVERY: Duration = Duration::from_secs(5);
/// Under `VICTORY_PIPE_ASYNC`, coalesce longer so a first-bind storm does not serialize every 5 s.
const SAVE_EVERY_ASYNC: Duration = Duration::from_secs(30);
const SHARD_MAX_BYTES: u64 = 32 << 20;
const MAX_SHARDS: u32 = 31;
/// Below this, a shard file is treated as truncated / corrupt without asking Metal.
const MIN_ARCHIVE_BYTES: u64 = 32;

/// Off-by-default async pipeline / archive path (`VICTORY_PIPE_ASYNC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeAsync {
    Off,
    On,
    /// Sync and async create; refuse if they disagree on success/failure.
    Check,
}

pub(crate) fn parse_pipe_async(v: &str) -> PipeAsync {
    let v = v.trim();
    if v.eq_ignore_ascii_case("check") {
        PipeAsync::Check
    } else if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") {
        PipeAsync::On
    } else {
        PipeAsync::Off
    }
}

/// Parsed once from `VICTORY_PIPE_ASYNC`.
pub fn pipe_async() -> PipeAsync {
    static MODE: OnceLock<PipeAsync> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PIPE_ASYNC") {
        Ok(v) => parse_pipe_async(&v),
        Err(_) => PipeAsync::Off,
    })
}

fn pipe_async_on() -> bool {
    matches!(pipe_async(), PipeAsync::On | PipeAsync::Check)
}

enum Job {
    Add {
        what: &'static str,
        add: Box<dyn FnOnce(&Archive) -> bool + Send>,
    },
    /// Drain prior adds, write the file if needed, then signal (tests / drop).
    Flush(mpsc::Sender<()>),
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Legacy: archive under `disk::dir()` when the shader cache is on.
    Legacy,
    /// Dedicated folder from `VICTORY_PIPELINE_ARCHIVE=<dir>`.
    Use,
    /// Archive lookup + always compile; refuse an archive hit if compile fails.
    Check,
}

/// Where archives live and whether check mode is on. `VICTORY_PIPELINE_ARCHIVE` unset keeps the
/// legacy cache-folder path; set to a directory for the dedicated archive; `check` for check mode.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PIPELINE_ARCHIVE") {
        Ok(v) if v.trim().eq_ignore_ascii_case("check") => Mode::Check,
        Ok(v) if v.trim().is_empty() || v.trim() == "0" => Mode::Legacy,
        Ok(_) => Mode::Use,
        Err(_) => Mode::Legacy,
    })
}

/// Dedicated archive folder when `VICTORY_PIPELINE_ARCHIVE` names a path.
pub(crate) fn dedicated_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let Ok(v) = std::env::var("VICTORY_PIPELINE_ARCHIVE") else {
            return None;
        };
        let v = v.trim();
        if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("check") {
            return None;
        }
        let dir = PathBuf::from(v);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("metal: no pipeline archive at {}: {e}", dir.display());
            return None;
        }
        Some(dir)
    })
    .as_deref()
}

/// Whether the process asked for the dedicated archive (Use or Check with a path / cache),
/// or `VICTORY_PIPE_ASYNC` wants a warm archive open before world entry.
pub(crate) fn load_at_start() -> bool {
    pipe_async_on()
        || matches!(mode(), Mode::Use | Mode::Check)
        || std::env::var_os("VICTORY_TRACE_PIPELINE_ARCHIVE").is_some()
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static HIT_NS: AtomicU64 = AtomicU64::new(0);
static MISS_NS: AtomicU64 = AtomicU64::new(0);

/// Archive hits and cold compiles since start, with total nanoseconds in each path.
pub fn counts() -> (u64, u64, u64, u64) {
    (
        HITS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
        HIT_NS.load(Ordering::Relaxed),
        MISS_NS.load(Ordering::Relaxed),
    )
}

fn trace_counts() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(mode(), Mode::Use | Mode::Check)
            || std::env::var("VICTORY_TRACE_PIPELINE_ARCHIVE").is_ok_and(|v| v.trim() == "1")
    })
}

fn note_hit(started: Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    HIT_NS.fetch_add(ns, Ordering::Relaxed);
    if trace_counts() && n.is_power_of_two() {
        let (h, m, hn, mn) = counts();
        eprintln!(
            "metal: pipeline archive so far hits={h} misses={m} hit_ms={} miss_ms={}",
            hn / 1_000_000,
            mn / 1_000_000
        );
    }
}

fn note_miss(started: Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    let n = MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    MISS_NS.fetch_add(ns, Ordering::Relaxed);
    if trace_counts() && n.is_power_of_two() {
        let (h, m, hn, mn) = counts();
        eprintln!(
            "metal: pipeline archive so far hits={h} misses={m} hit_ms={} miss_ms={}",
            hn / 1_000_000,
            mn / 1_000_000
        );
    }
}

pub(crate) struct Archive {
    /// Background write target; never placed in `list` until the next process open.
    archive: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    /// Immutable read archives loaded at open — lookups take no lock (Johnny 87102a0).
    list: Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>,
    path: std::path::PathBuf,
    shard_idx: u32,
    added: AtomicU32,
    jobs: Mutex<Vec<Job>>,
    wake: Condvar,
    write_lock: Mutex<()>,
    check: bool,
}

// SAFETY: read `list` is immutable; writes are serialized on `write_lock` / the worker.
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        let dir = dedicated_dir()
            .map(Path::to_path_buf)
            .or_else(|| crate::disk::dir().map(Path::to_path_buf))?;
        Self::open_in(dev, &dir)
    }

    fn open_in(dev: &Dev, dir: &Path) -> Option<Arc<Archive>> {
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        // Dedicated folder: pin the file to this GPU + OS build. Legacy cache folder keeps the
        // old `pipelines-<gpu8>.metalarchive` name so warm runs stay warm.
        let tag = if dedicated_dir().is_some() {
            let os = crate::disk::os_build();
            let os = if os.is_empty() { "unknown".into() } else { os };
            format!("{}-{}", &gpu[..8], os)
        } else {
            gpu[..8].to_string()
        };
        let shard_path = |idx: u32| {
            if idx == 0 {
                dir.join(format!("pipelines-{tag}.metalarchive"))
            } else {
                dir.join(format!("pipelines-{tag}-{idx:02}.metalarchive"))
            }
        };
        let make = |path: Option<&Path>| {
            let d = MTLBinaryArchiveDescriptor::new();
            if let Some(path) = path {
                d.setUrl(Some(&url(path)));
            }
            dev.newBinaryArchiveWithDescriptor_error(&d)
        };
        let mut loaded = Vec::new();
        let mut last_existing = None::<u32>;
        let mut last_size = 0u64;
        let mut rejected = 0u32;
        for idx in 0..=MAX_SHARDS {
            let path = shard_path(idx);
            let sz = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            if sz == 0 {
                continue;
            }
            if sz < MIN_ARCHIVE_BYTES {
                let _ = std::fs::remove_file(&path);
                rejected += 1;
                continue;
            }
            match make(Some(&path)) {
                Ok(a) => {
                    loaded.push(a);
                    last_existing = Some(idx);
                    last_size = sz;
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&path);
                    rejected += 1;
                }
            }
        }
        let write_idx = match last_existing {
            None => 0,
            Some(i) if last_size < SHARD_MAX_BYTES => i,
            Some(i) if i < MAX_SHARDS => i + 1,
            Some(_) => MAX_SHARDS,
        };
        let path = shard_path(write_idx);
        let write_sz = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let archive = if write_sz >= MIN_ARCHIVE_BYTES && write_sz < SHARD_MAX_BYTES {
            make(Some(&path)).or_else(|_| {
                let _ = std::fs::remove_file(&path);
                make(None)
            }).ok()?
        } else {
            if write_sz > 0 && write_sz < MIN_ARCHIVE_BYTES {
                let _ = std::fs::remove_file(&path);
                rejected += 1;
            }
            make(None).ok()?
        };
        let shards = loaded.len();
        let list = NSArray::from_retained_slice(&loaded);
        let check = mode() == Mode::Check;
        let archive = Arc::new(Archive {
            archive,
            list,
            path: path.clone(),
            shard_idx: write_idx,
            added: AtomicU32::new(0),
            jobs: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            write_lock: Mutex::new(()),
            check,
        });
        tracing::info!(
            shards,
            rejected,
            check,
            path = %path.display(),
            "metal: pipeline archive loaded"
        );
        let weak = Arc::downgrade(&archive);
        let _ = std::thread::Builder::new()
            .name("pipeline-archive".into())
            .spawn(move || Archive::worker(weak));
        Some(archive)
    }

    fn worker(weak: std::sync::Weak<Archive>) {
        if pipe_async_on() {
            if victory_platform::qos::ThreadQosMode::configured().applies() {
                victory_platform::thread::apply_named_host_role("pipeline-archive");
            } else {
                const QOS_CLASS_UTILITY: u32 = 0x11;
                unsafe extern "C" {
                    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                }
                // SAFETY: libSystem documented call for the calling thread only.
                unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
            }
        }
        let save_every = if pipe_async_on() {
            SAVE_EVERY_ASYNC
        } else {
            SAVE_EVERY
        };
        let mut next_save = Instant::now() + save_every;
        let mut dirty_since_save = false;
        loop {
            let Some(a) = weak.upgrade() else {
                return;
            };
            let mut jobs = a.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let batch = loop {
                if !jobs.is_empty() {
                    let batch = std::mem::take(&mut *jobs);
                    drop(jobs);
                    break batch;
                }
                let now = Instant::now();
                // Coalesce: only serialize when the add queue is idle (no new global lock).
                if now >= next_save && dirty_since_save {
                    next_save = now + save_every;
                    dirty_since_save = false;
                    drop(jobs);
                    a.write_file();
                    break Vec::new();
                }
                if now >= next_save {
                    next_save = now + save_every;
                }
                let (j, _) = a
                    .wake
                    .wait_timeout(jobs, next_save.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                jobs = j;
                if weak.upgrade().is_none() {
                    return;
                }
            };
            for job in batch {
                match job {
                    Job::Quit => return,
                    Job::Flush(done) => {
                        a.write_file();
                        dirty_since_save = false;
                        let _ = done.send(());
                    }
                    Job::Add { what, add } => {
                        let started = Instant::now();
                        let _write = a.write_lock.lock().unwrap_or_else(|e| e.into_inner());
                        if add(&a) {
                            a.added.fetch_add(1, Ordering::Relaxed);
                            dirty_since_save = true;
                        }
                        note(started, what);
                    }
                }
            }
        }
    }

    fn add(&self, what: &'static str, add: impl FnOnce(&Archive) -> bool + Send + 'static) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Job::Add {
                what,
                add: Box::new(add),
            });
        self.wake.notify_one();
    }

    /// Waits until queued adds have run and the file is written (tests / drop).
    fn save(&self) {
        let (tx, rx) = mpsc::channel();
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Job::Flush(tx));
        self.wake.notify_one();
        let _ = rx.recv_timeout(Duration::from_secs(60));
    }

    fn write_file(&self) {
        let _write = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.added.swap(0, Ordering::Relaxed) == 0 {
            return;
        }
        let started = Instant::now();
        let tmp = self.path.with_extension(format!("{}.tmp", std::process::id()));
        if self.archive.serializeToURL_error(&url(&tmp)).is_err()
            || std::fs::rename(&tmp, &self.path).is_err()
        {
            let _ = std::fs::remove_file(&tmp);
            note(started, "pipeline archive write failed");
            return;
        }
        note(started, "pipeline archive written");
        let sz = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if sz >= SHARD_MAX_BYTES && self.shard_idx < MAX_SHARDS {
            // Next adds go to a fresh shard; reads keep the immutable `list` from open.
            tracing::info!(shard = self.shard_idx, sz, "pipeline archive shard full; next open loads it read-only");
        }
    }

    pub(crate) fn render(
        &self,
        dev: &Dev,
        d: &MTLRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let started = Instant::now();
        let hit = if self.list.count() > 0 {
            d.setBinaryArchives(Some(&self.list));
            dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()
        } else {
            None
        };
        if let Some(p) = hit {
            if self.check {
                d.setBinaryArchives(None);
                if let Err(e) = compile_render(dev, d, crash_key) {
                    return Err(format!(
                        "pipeline archive check failed (archive hit, compile refused): {e}"
                    ));
                }
            }
            note_hit(started);
            note(started, "render pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_render(dev, d, crash_key)?;
        note_miss(started);
        let desc = Sendable(d.copy());
        self.add("render pipeline added to the archive", move |a| {
            let desc = desc;
            a.archive
                .addRenderPipelineFunctionsWithDescriptor_error(&desc.0)
                .is_ok()
        });
        Ok(p)
    }

    pub(crate) fn mesh(
        &self,
        dev: &Dev,
        d: &MTLMeshRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<RenderPso, String> {
        let started = Instant::now();
        if let Some(p) = self.archived_mesh(dev, d) {
            if self.check {
                d.setBinaryArchives(None);
                if let Err(e) = compile_mesh(dev, d, crash_key) {
                    return Err(format!(
                        "pipeline archive check failed (archive hit, compile refused): {e}"
                    ));
                }
            }
            note_hit(started);
            note(started, "mesh pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_mesh(dev, d, crash_key)?;
        note_miss(started);
        let desc = Sendable(d.copy());
        self.add("mesh pipeline added to the archive", move |a| {
            let desc = desc;
            a.archive
                .addMeshRenderPipelineFunctionsWithDescriptor_error(&desc.0)
                .is_ok()
        });
        Ok(p)
    }

    fn archived_mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Option<RenderPso> {
        if self.list.count() == 0 {
            return None;
        }
        d.setBinaryArchives(Some(&self.list));
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .ok()
    }

    pub(crate) fn compute(
        &self,
        dev: &Dev,
        d: &MTLComputePipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let started = Instant::now();
        let hit = if self.list.count() > 0 {
            d.setBinaryArchives(Some(&self.list));
            dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()
        } else {
            None
        };
        if let Some(p) = hit {
            if self.check {
                d.setBinaryArchives(None);
                if let Err(e) = compile_compute(dev, d, crash_key) {
                    return Err(format!(
                        "pipeline archive check failed (archive hit, compile refused): {e}"
                    ));
                }
            }
            note_hit(started);
            note(started, "compute pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_compute(dev, d, crash_key)?;
        note_miss(started);
        let desc = Sendable(d.copy());
        self.add("compute pipeline added to the archive", move |a| {
            let desc = desc;
            a.archive
                .addComputePipelineFunctionsWithDescriptor_error(&desc.0)
                .is_ok()
        });
        Ok(p)
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        self.save();
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Job::Quit);
        self.wake.notify_one();
    }
}

/// How long a render pipeline may compile before it is refused for this run. Metal's compiler
/// service crashes on some pipelines, and Metal retries before it reports the crash: about 30 s a
/// pipeline on macOS 15 (0.7 s on macOS 27), on the frame. A normal compile takes well under this.
/// shortcut: a pipeline that compiles slower than this is refused for the run, and the compile it
/// finishes is dropped (not archived); keep it in the archive if a real one ever needs longer.
/// It was 10 s while the frame's thread waited for it. Compiles now run side by side on the
/// `pipeline-compile` threads, where a cold world frame's took up to 15 s each, and the frame
/// waits for them only inside its own budget (`metal::within`).
const COMPILE_DEADLINE: Duration = Duration::from_secs(60);

type RenderPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputePso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub(crate) struct Sendable<T>(pub(crate) T);
// SAFETY: Metal objects may be used from any thread; only the owning job uses them once moved.
unsafe impl<T> Send for Sendable<T> {}

fn compile_with_deadline<P: 'static>(
    what: &str,
    crash_key: &str,
    compile: impl FnOnce() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    let job = move || Sendable(compile());
    let late_key = crash_key.to_owned();
    let started = Instant::now();
    let made = with_deadline(COMPILE_DEADLINE, job, move |r| remember_crash(&r.0, &late_key));
    note(started, what);
    let Some(Sendable(r)) = made else {
        return Err(format!(
            "Metal's compiler took over {} s (refused for this run; a crash is remembered when it ends)",
            COMPILE_DEADLINE.as_secs()
        ));
    };
    remember_crash(&r, crash_key);
    r
}

fn compile_render_sync(
    dev: &Dev,
    d: &MTLRenderPipelineDescriptor,
) -> Result<RenderPso, String> {
    dev.newRenderPipelineStateWithDescriptor_error(d)
        .map_err(|e| e.localizedDescription().to_string())
}

fn compile_mesh_sync(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Result<RenderPso, String> {
    dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
        d,
        MTLPipelineOption::None,
        None,
    )
    .map_err(|e| e.localizedDescription().to_string())
}

fn compile_compute_sync(
    dev: &Dev,
    d: &MTLComputePipelineDescriptor,
) -> Result<ComputePso, String> {
    dev.newComputePipelineStateWithDescriptor_options_reflection_error(
        d,
        MTLPipelineOption::None,
        None,
    )
    .map_err(|e| e.localizedDescription().to_string())
}

fn retain_pso<T: ?Sized>(p: *mut ProtocolObject<T>) -> Option<Retained<ProtocolObject<T>>> {
    // SAFETY: Metal hands a live pipeline state pointer into the completion handler.
    unsafe { Retained::retain(p) }
}

fn ns_error(err: *mut NSError) -> String {
    if err.is_null() {
        "Metal pipeline create failed".into()
    } else {
        // SAFETY: non-null NSError from Metal's completion handler.
        unsafe { &*err }.localizedDescription().to_string()
    }
}

fn compile_render_async(
    dev: &Dev,
    d: &MTLRenderPipelineDescriptor,
) -> Result<RenderPso, String> {
    let (tx, rx) = mpsc::channel::<Result<RenderPso, String>>();
    let tx = Mutex::new(Some(tx));
    let done = block2::RcBlock::new(
        move |pso: *mut ProtocolObject<dyn MTLRenderPipelineState>, err: *mut NSError| {
            let r = if pso.is_null() {
                Err(ns_error(err))
            } else {
                retain_pso(pso).ok_or_else(|| "null render pipeline from async create".into())
            };
            if let Ok(mut g) = tx.lock()
                && let Some(tx) = g.take()
            {
                let _ = tx.send(r);
            }
        },
    );
    // SAFETY: Metal retains the handler until the create finishes.
    unsafe {
        dev.newRenderPipelineStateWithDescriptor_completionHandler(d, &*done as *const _ as *mut _);
    }
    match rx.recv_timeout(COMPILE_DEADLINE) {
        Ok(r) => r,
        Err(_) => Err(format!(
            "Metal's async render create took over {} s (refused for this run)",
            COMPILE_DEADLINE.as_secs()
        )),
    }
}

fn compile_mesh_async(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Result<RenderPso, String> {
    let (tx, rx) = mpsc::channel::<Result<RenderPso, String>>();
    let tx = Mutex::new(Some(tx));
    let done = block2::RcBlock::new(
        move |pso: *mut ProtocolObject<dyn MTLRenderPipelineState>,
              _refl: *mut MTLRenderPipelineReflection,
              err: *mut NSError| {
            let r = if pso.is_null() {
                Err(ns_error(err))
            } else {
                retain_pso(pso).ok_or_else(|| "null mesh pipeline from async create".into())
            };
            if let Ok(mut g) = tx.lock()
                && let Some(tx) = g.take()
            {
                let _ = tx.send(r);
            }
        },
    );
    // SAFETY: Metal retains the handler until the create finishes.
    unsafe {
        dev.newRenderPipelineStateWithMeshDescriptor_options_completionHandler(
            d,
            MTLPipelineOption::None,
            &*done as *const _ as *mut _,
        );
    }
    match rx.recv_timeout(COMPILE_DEADLINE) {
        Ok(r) => r,
        Err(_) => Err(format!(
            "Metal's async mesh create took over {} s (refused for this run)",
            COMPILE_DEADLINE.as_secs()
        )),
    }
}

fn compile_compute_async(
    dev: &Dev,
    d: &MTLComputePipelineDescriptor,
) -> Result<ComputePso, String> {
    let (tx, rx) = mpsc::channel::<Result<ComputePso, String>>();
    let tx = Mutex::new(Some(tx));
    let done = block2::RcBlock::new(
        move |pso: *mut ProtocolObject<dyn MTLComputePipelineState>,
              _refl: *mut MTLComputePipelineReflection,
              err: *mut NSError| {
            let r = if pso.is_null() {
                Err(ns_error(err))
            } else {
                retain_pso(pso).ok_or_else(|| "null compute pipeline from async create".into())
            };
            if let Ok(mut g) = tx.lock()
                && let Some(tx) = g.take()
            {
                let _ = tx.send(r);
            }
        },
    );
    // SAFETY: Metal retains the handler until the create finishes.
    unsafe {
        dev.newComputePipelineStateWithDescriptor_options_completionHandler(
            d,
            MTLPipelineOption::None,
            &*done as *const _ as *mut _,
        );
    }
    match rx.recv_timeout(COMPILE_DEADLINE) {
        Ok(r) => r,
        Err(_) => Err(format!(
            "Metal's async compute create took over {} s (refused for this run)",
            COMPILE_DEADLINE.as_secs()
        )),
    }
}

fn agree_or_fail<P>(
    sync: Result<P, String>,
    async_r: Result<P, String>,
    what: &str,
) -> Result<P, String> {
    match (sync, async_r) {
        (Ok(p), Ok(_)) => Ok(p),
        (Err(e), Err(_)) => Err(e),
        (Ok(_), Err(e)) => Err(format!(
            "pipeline async check failed ({what}: sync ok, async refused): {e}"
        )),
        (Err(e), Ok(_)) => Err(format!(
            "pipeline async check failed ({what}: async ok, sync refused): {e}"
        )),
    }
}

pub(crate) fn compile_render(
    dev: &Dev,
    d: &MTLRenderPipelineDescriptor,
    crash_key: &str,
) -> Result<RenderPso, String> {
    match pipe_async() {
        PipeAsync::Off => {
            let job = Sendable((dev.clone(), d.copy()));
            compile_with_deadline("render pipeline compiled", crash_key, move || {
                let job = job;
                let (dev, d) = &job.0;
                compile_render_sync(dev, d)
            })
        }
        PipeAsync::On => {
            let started = Instant::now();
            let r = compile_render_async(dev, d);
            note(started, "render pipeline compiled async");
            remember_crash(&r, crash_key);
            r
        }
        PipeAsync::Check => {
            let started = Instant::now();
            let async_r = compile_render_async(dev, d);
            let sync = compile_render_sync(dev, d);
            let r = agree_or_fail(sync, async_r, "render");
            note(started, "render pipeline compiled check");
            remember_crash(&r, crash_key);
            r
        }
    }
}

pub(crate) fn compile_mesh(
    dev: &Dev,
    d: &MTLMeshRenderPipelineDescriptor,
    crash_key: &str,
) -> Result<RenderPso, String> {
    match pipe_async() {
        PipeAsync::Off => {
            let job = Sendable((dev.clone(), d.copy()));
            compile_with_deadline("mesh pipeline compiled", crash_key, move || {
                let job = job;
                let (dev, d) = &job.0;
                compile_mesh_sync(dev, d)
            })
        }
        PipeAsync::On => {
            let started = Instant::now();
            let r = compile_mesh_async(dev, d);
            note(started, "mesh pipeline compiled async");
            remember_crash(&r, crash_key);
            r
        }
        PipeAsync::Check => {
            let started = Instant::now();
            let async_r = compile_mesh_async(dev, d);
            let sync = compile_mesh_sync(dev, d);
            let r = agree_or_fail(sync, async_r, "mesh");
            note(started, "mesh pipeline compiled check");
            remember_crash(&r, crash_key);
            r
        }
    }
}

pub(crate) fn compile_compute(
    dev: &Dev,
    d: &MTLComputePipelineDescriptor,
    crash_key: &str,
) -> Result<ComputePso, String> {
    match pipe_async() {
        PipeAsync::Off => {
            let job = Sendable((dev.clone(), d.copy()));
            compile_with_deadline("compute pipeline compiled", crash_key, move || {
                let job = job;
                let (dev, d) = &job.0;
                compile_compute_sync(dev, d)
            })
        }
        PipeAsync::On => {
            let started = Instant::now();
            let r = compile_compute_async(dev, d);
            note(started, "compute pipeline compiled async");
            remember_crash(&r, crash_key);
            r
        }
        PipeAsync::Check => {
            let started = Instant::now();
            let async_r = compile_compute_async(dev, d);
            let sync = compile_compute_sync(dev, d);
            let r = agree_or_fail(sync, async_r, "compute");
            note(started, "compute pipeline compiled check");
            remember_crash(&r, crash_key);
            r
        }
    }
}

pub fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED")
        || error.contains("Compiler encountered an internal error")
}

fn note(started: Instant, what: &str) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!("metal: {what}: {ms} ms");
    }
}

fn remember_crash<T>(r: &Result<T, String>, key: &str) {
    if let Err(e) = r
        && is_compiler_crash(e)
    {
        crate::disk::remember_crash(key.as_bytes());
    }
}

fn with_deadline<T: Send + 'static>(
    deadline: Duration,
    f: impl FnOnce() -> T + Send + 'static,
    late: impl FnOnce(T) + Send + 'static,
) -> Option<T> {
    use std::sync::{Arc, Mutex, mpsc};
    let gave_up = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = gave_up.clone();
    std::thread::spawn(move || {
        let r = f();
        let gave_up = flag.lock().unwrap_or_else(|e| e.into_inner());
        if *gave_up {
            late(r);
        } else {
            let _ = tx.send(r);
        }
    });
    match rx.recv_timeout(deadline) {
        Ok(r) => Some(r),
        Err(_) => {
            *gave_up.lock().unwrap_or_else(|e| e.into_inner()) = true;
            rx.try_recv().ok()
        }
    }
}

fn url(p: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_result_past_its_deadline_goes_to_the_late_handler() {
        let (tx, rx) = mpsc::channel();
        let quick = with_deadline(Duration::from_secs(5), || 1, |_| panic!("not late"));
        assert_eq!(quick, Some(1));
        let slow = with_deadline(
            Duration::from_millis(10),
            || {
                std::thread::sleep(Duration::from_millis(200));
                2
            },
            move |r| tx.send(r).unwrap(),
        );
        assert_eq!(slow, None);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(2));
    }

    #[test]
    fn recognizes_reported_metal_compiler_failures() {
        assert!(is_compiler_crash("Compiler encountered an internal error"));
        assert!(is_compiler_crash(
            "Compilation failed: Compiler encountered an internal error."
        ));
        assert!(is_compiler_crash(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
        ));
        assert!(!is_compiler_crash(
            "Fragment input mismatching vertex shader output type"
        ));
        assert!(!is_compiler_crash("not enough memory to create pipeline"));
    }

    fn mesh_descriptor(dev: &Dev) -> Retained<MTLMeshRenderPipelineDescriptor> {
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Corner { float4 position [[position]]; };
            using Triangle = metal::mesh<Corner, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void test_mesh(Triangle out) {
                out.set_primitive_count(1);
                for (uint i = 0; i < 3; i++) {
                    Corner c;
                    c.position = float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    out.set_vertex(i, c);
                    out.set_index(i, i);
                }
            }
            fragment float4 test_fragment() { return float4(0.0, 1.0, 0.0, 1.0); }
        "#;
        let library = dev
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .expect("test shaders");
        let d = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: the functions are of the stages they are set as; the descriptor has attachment 0.
        unsafe {
            d.setMeshFunction(
                library
                    .newFunctionWithName(&NSString::from_str("test_mesh"))
                    .as_deref(),
            );
            d.setFragmentFunction(
                library
                    .newFunctionWithName(&NSString::from_str("test_fragment"))
                    .as_deref(),
            );
            d.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        d
    }

    #[test]
    fn a_mesh_pipeline_is_kept_in_the_archive() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(first.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(second.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }

    #[test]
    fn compute_archive_hits_after_flush_across_reloaded_libraries() {
        let Some(m) = crate::metal::Metal::new().ok() else {
            return;
        };
        let Some(msc) = m.msc().ok() else {
            return;
        };
        let affine = include_bytes!("../tests/affine.dxil");
        let (_, lib) = msc.convert(affine, None).unwrap();
        let dir = tempfile::tempdir().unwrap();

        let l1 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name1 = l1.functionNames().iter().next().unwrap();
        let f1 = l1.newFunctionWithName(&name1).unwrap();
        let d1 = MTLComputePipelineDescriptor::new();
        d1.setComputeFunction(Some(&f1));

        let a1 = Archive::open_in(&m.dev, dir.path()).unwrap();
        let before = counts();
        a1.compute(&m.dev, &d1, "affine").unwrap();
        a1.save();
        assert_eq!(a1.added.load(Ordering::Relaxed), 0);
        assert!(a1.path.exists());
        let after_miss = counts();
        assert!(after_miss.1 > before.1, "first create is a miss/compile");

        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a2.compute(&m.dev, &d2, "affine")
            .expect("second create served from the archive");
        let after_hit = counts();
        assert!(after_hit.0 > after_miss.0, "second create is an archive hit");
    }

    #[test]
    fn a_truncated_archive_file_is_rejected_and_rebuilt() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let path = dir
            .path()
            .join(format!("pipelines-{}.metalarchive", &gpu[..8]));
        std::fs::write(&path, [0u8; 8]).unwrap();
        let a = Archive::open_in(&dev, dir.path()).expect("open after truncated reject");
        assert_eq!(a.list.count(), 0, "truncated shard must not be trusted");
        assert!(
            !path.exists() || std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) == 0,
            "truncated file removed or emptied"
        );
        assert!(a.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        a.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        a.save();
        drop(a);
        let again = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(
            again.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some(),
            "rebuilt archive serves the pipeline"
        );
    }

    #[test]
    fn pipe_async_env_values() {
        assert_eq!(parse_pipe_async(""), PipeAsync::Off);
        assert_eq!(parse_pipe_async("0"), PipeAsync::Off);
        assert_eq!(parse_pipe_async("1"), PipeAsync::On);
        assert_eq!(parse_pipe_async("on"), PipeAsync::On);
        assert_eq!(parse_pipe_async("CHECK"), PipeAsync::Check);
    }

    #[test]
    fn agree_or_fail_is_closed_on_disagreement() {
        assert!(agree_or_fail(Ok(1), Ok(2), "t").is_ok());
        assert!(agree_or_fail::<i32>(Err("a".into()), Err("b".into()), "t").is_err());
        let e = agree_or_fail(Ok(1), Err("async".into()), "mesh").unwrap_err();
        assert!(e.contains("sync ok, async refused"), "{e}");
        let e = agree_or_fail(Err("sync".into()), Ok(1), "mesh").unwrap_err();
        assert!(e.contains("async ok, sync refused"), "{e}");
    }

    #[test]
    fn async_mesh_create_matches_sync() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let d = mesh_descriptor(&dev);
        let sync = compile_mesh_sync(&dev, &d).expect("sync mesh");
        let async_r = compile_mesh_async(&dev, &d).expect("async mesh");
        // Both produced a live PSO; check mode only compares success/failure.
        drop(sync);
        drop(async_r);
        let d2 = mesh_descriptor(&dev);
        let checked = agree_or_fail(
            compile_mesh_sync(&dev, &d2),
            compile_mesh_async(&dev, &d2),
            "mesh",
        );
        assert!(checked.is_ok(), "{checked:?}");
    }

    #[test]
    fn archive_save_flush_does_not_need_frame_lock() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        assert_eq!(a.list.count(), 0);
        a.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        a.save();
        assert!(a.path.exists() || a.added.load(Ordering::Relaxed) == 0);
        drop(a);
        let again = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(again.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }
}
