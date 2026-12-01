//! Compiled pipeline states in sharded `MTLBinaryArchive` files (`disk::use_dir`).
//! Johnny 87102a0: immutable `list` of read archives (no lock on lookup) plus a background
//! write archive capped at 32 MiB per shard. A miss compiles then queues an add; serialize
//! runs on the archive worker.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSCopying, NSString, NSURL};
use objc2_metal::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const SAVE_EVERY: Duration = Duration::from_secs(5);
const SHARD_MAX_BYTES: u64 = 32 << 20;
const MAX_SHARDS: u32 = 31;

enum Job {
    Add {
        what: &'static str,
        add: Box<dyn FnOnce(&Archive) -> bool + Send>,
    },
    /// Drain prior adds, write the file if needed, then signal (tests / drop).
    Flush(mpsc::Sender<()>),
    Quit,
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
}

// SAFETY: read `list` is immutable; writes are serialized on `write_lock` / the worker.
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        Self::open_in(dev, crate::disk::dir()?)
    }

    fn open_in(dev: &Dev, dir: &std::path::Path) -> Option<Arc<Archive>> {
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let shard_path = |idx: u32| {
            if idx == 0 {
                dir.join(format!("pipelines-{}.metalarchive", &gpu[..8]))
            } else {
                dir.join(format!("pipelines-{}-{idx:02}.metalarchive", &gpu[..8]))
            }
        };
        let make = |path: Option<&std::path::Path>| {
            let d = MTLBinaryArchiveDescriptor::new();
            if let Some(path) = path {
                d.setUrl(Some(&url(path)));
            }
            dev.newBinaryArchiveWithDescriptor_error(&d)
        };
        let mut loaded = Vec::new();
        let mut last_existing = None::<u32>;
        let mut last_size = 0u64;
        for idx in 0..=MAX_SHARDS {
            let path = shard_path(idx);
            let sz = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            if sz == 0 {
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
        let archive = if write_sz > 0 && write_sz < SHARD_MAX_BYTES {
            make(Some(&path)).or_else(|_| make(None)).ok()?
        } else {
            make(None).ok()?
        };
        let list = NSArray::from_retained_slice(&loaded);
        let archive = Arc::new(Archive {
            archive,
            list,
            path,
            shard_idx: write_idx,
            added: AtomicU32::new(0),
            jobs: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            write_lock: Mutex::new(()),
        });
        let weak = Arc::downgrade(&archive);
        let _ = std::thread::Builder::new()
            .name("pipeline-archive".into())
            .spawn(move || Archive::worker(weak));
        Some(archive)
    }

    fn worker(weak: std::sync::Weak<Archive>) {
        let mut next_save = Instant::now() + SAVE_EVERY;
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
                if now >= next_save {
                    next_save = now + SAVE_EVERY;
                    drop(jobs);
                    a.write_file();
                    break Vec::new();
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
                        let _ = done.send(());
                    }
                    Job::Add { what, add } => {
                        let started = Instant::now();
                        let _write = a.write_lock.lock().unwrap_or_else(|e| e.into_inner());
                        if add(&a) {
                            a.added.fetch_add(1, Ordering::Relaxed);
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
        if self.list.count() > 0 {
            d.setBinaryArchives(Some(&self.list));
            if let Ok(p) = dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            ) {
                note(started, "render pipeline from the archive");
                return Ok(p);
            }
        }
        d.setBinaryArchives(None);
        let p = compile_render(dev, d, crash_key)?;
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
            note(started, "mesh pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_mesh(dev, d, crash_key)?;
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
        if self.list.count() > 0 {
            d.setBinaryArchives(Some(&self.list));
            if let Ok(p) = dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            ) {
                note(started, "compute pipeline from the archive");
                return Ok(p);
            }
        }
        d.setBinaryArchives(None);
        let p = compile_compute(dev, d, crash_key)?;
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

pub(crate) fn compile_render(
    dev: &Dev,
    d: &MTLRenderPipelineDescriptor,
    crash_key: &str,
) -> Result<RenderPso, String> {
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("render pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithDescriptor_error(d)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

pub(crate) fn compile_mesh(
    dev: &Dev,
    d: &MTLMeshRenderPipelineDescriptor,
    crash_key: &str,
) -> Result<RenderPso, String> {
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("mesh pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::None,
            None,
        )
        .map_err(|e| e.localizedDescription().to_string())
    })
}

pub(crate) fn compile_compute(
    dev: &Dev,
    d: &MTLComputePipelineDescriptor,
    crash_key: &str,
) -> Result<ComputePso, String> {
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("compute pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::None,
            None,
        )
        .map_err(|e| e.localizedDescription().to_string())
    })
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
        a1.compute(&m.dev, &d1, "affine").unwrap();
        a1.save();
        assert_eq!(a1.added.load(Ordering::Relaxed), 0);
        assert!(a1.path.exists());

        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        d2.setBinaryArchives(Some(&a2.list));
        m.dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &d2,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("archive hit after flush");
    }
}
