//! Compiled pipeline states kept across runs in `MTLBinaryArchive`s, a few files a run in the
//! library cache's folder (`disk::use_dir`). A run loads the archive files of its GPU that the
//! caps keep ([`keep_files`]) and looks a pipeline up in all of them first (failing on a miss); a
//! miss is compiled as before and queued. The `pipeline-archive` thread adds what is queued to a
//! new archive and, every [`WRITE_EVERY`] while there are new ones, writes that archive to a file
//! of its own and begins another (no lookup or compile waits for a write or an add; a lookup
//! during an add searches all but the archive being added to, `Archive::settled`). The exit paths
//! ([`save_pipeline_archives`]) and a dropped backend add and write what is left.
//!
//! **An archive is written once, and only looked in from then on.** Metal loses pipelines of one
//! that is added to after it was written and then written again (macOS 26.5, with and without
//! Rosetta). Of 16 converted pipelines saved two at a time, 2 were kept and half of the writes
//! failed (`expecting 'fragment' stage`); of 600 small ones saved eight at a time, 280 were kept
//! and no write failed. Written once each, all are kept.
//!
//! **An archive is also kept small.** Metal's compiler service can crash on a big write, which
//! then fails. On an M5 with macOS 26.5.1, under Rosetta, 1,123 kept compute pipelines failed above
//! about 415 MB, whether that was 391 or 1,102 of them (three orders, each limit tried three
//! times). **Size is not all of it:** later, one write of 1,942 (821 MB) worked. Those were already
//! in macOS's cache and slow to add; the 1,123 had just been compiled and were quick to add.
//! Whether that is why is not known. So a write is at most [`MAX_WRITE`] pipelines, and one that
//! still crashes the service is split (`Archive::write_out`).
//!
//! Limits: a run killed outright (SIGKILL, a reset) loses what it added since its last write, up
//! to about [`WRITE_EVERY`] (32 times that late in a long run, [`DOUBLE_AFTER`]) and a round's adds
//! and write, what is still queued and parts of a split not yet written. A pipeline that
//! crashes the service in a write of its own is lost for later runs, which add it again; so are
//! those of a write that fails otherwise (a full disk), or at an exit with no time left to split
//! it. A file Metal refuses (another GPU or OS) is deleted.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::time::{Duration, Instant, SystemTime};

const SAVE_EVERY: Duration = Duration::from_secs(5);

/// How long pipelines added may wait to be written (the exit paths write them at once). Each write
/// is a file of its own, which every later run opens and searches, so writes are few.
const WRITE_EVERY: Duration = Duration::from_secs(60);

/// Faster archive flush while `BAREMETAL_PSO_MANIFEST` captures a run (graphics/mesh need the file).
const WRITE_EVERY_MANIFEST: Duration = Duration::from_secs(15);

fn write_every() -> Duration {
    use std::sync::OnceLock;
    static EVERY: OnceLock<Duration> = OnceLock::new();
    *EVERY.get_or_init(|| {
        match std::env::var("BAREMETAL_PSO_MANIFEST") {
            Ok(v) if !v.trim().is_empty() && v.trim() != "0" => WRITE_EVERY_MANIFEST,
            _ => WRITE_EVERY,
        }
    })
}

/// A run's timed writes (those [`WRITE_EVERY`] sets off, not full archives) after which the wait
/// doubles, again and again up to [`MAX_DOUBLINGS`]: a long run that misses a little all the time
/// wrote a file a minute, and every later run opens and searches them all. With this a run makes
/// about 40 in its first four hours.
const DOUBLE_AFTER: u32 = 8;
const MAX_DOUBLINGS: u32 = 5;

/// How long a split may go on in one round of the writer. An exit waits for the round, for 8 s in
/// all; what is left goes on in the next round, or at the exit in its time. It is asked between
/// parts and between the pipelines added again, so an add or a write under way can pass it.
const SPLIT_FOR: Duration = Duration::from_secs(1);

/// Most pipelines of one write (see the top of this file). Guess: far enough below the sizes Metal
/// was seen to fail at. The 280 largest of 1,123 compute pipelines made 367 MB and were written; render and
/// mesh pipelines were not measured, so a write that fails is split too.
const MAX_WRITE: usize = 128;

/// Most small archive files (those of runs with none of [`BIG_ARCHIVE_BYTES`]) [`Archive::open_in`]
/// loads, whole runs, newest first (the newest run whatever its number); the rest are deleted. Each run with a miss writes a file, so many short runs left
/// many small files, and every lookup searches all of them. Big files don't count (#207).
/// Raised from 64: open-world runs write ~12–13 MiB shards and were deleted under the old cap,
/// forcing multi-second cold Metal compute PSO compiles (43 s max wall stall).
const MAX_ARCHIVE_FILES: usize = 128;

/// Most bytes of pipeline archives [`Archive::open_in`] loads; the rest are deleted. Because
/// `metal/` outlives translator builds (#19), every translator change whose DXIL differs adds
/// pipelines while `MTLBinaryArchive` has no entry eviction. A world run adds ~30-80 MiB and a full
/// offline warm about 800 MiB. Newest substantial small runs take a reserved slice first
/// ([`SMALL_RUN_RESERVE_BYTES`]); big warms then fill what is left, then other small runs, so a
/// full set of warms cannot delete the gameplay archives a later frame still needs (#207 family).
const MAX_ARCHIVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Bytes of [`MAX_ARCHIVE_BYTES`] kept for the newest substantial small runs before big warms
/// claim the rest. Without this, seven ~580 MiB warms fill the 4 GiB cap alone and the newest
/// gameplay run (~30–80 MiB of cold compute PSOs) is deleted on the next open, forcing multi-second
/// recompiles of pipelines that run just paid for. Guess: ~3 world-run archives.
const SMALL_RUN_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// An archive file at least this big is a warm (an offline `translate --cache`, about 800 MiB),
/// kept ahead of older run files by both caps once the newest small runs have their reserve.
/// Files are never stamped on load (#193), so write age is all the caps can see: without the
/// warm/small split, a warm every run hits was the oldest file and went first (#207). Guess: 128
/// MiB, above a world run's own file (~30-80 MiB) so run files compete as small ones, but low
/// enough that multi-scene prewarm shards (~128–256 MiB) stay protected ahead of older small run
/// files. At 64 MiB, 16 newer world-run files of ~78 MiB counted as big, took the budget newest
/// first and pushed the warm out (review of #237).
const BIG_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;

/// Below this, a small run is a fragment (empty / tiny prewarm flush). Count-cap eviction drops
/// fragments before any larger small run, so 30–180 MiB warm shards are never deleted to keep
/// 0–1 MiB files (v412 deleted a 169 MiB archive under the 64-file cap).
const FRAGMENT_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024;

/// After serialize, skip renaming into place when the file is empty or only a tiny header: those
/// still consume a slot under [`MAX_ARCHIVE_FILES`] and push real warm shards out.
const MIN_WRITE_ARCHIVE_BYTES: u64 = 4 * 1024;

/// Why [`keep_runs`] drops a run's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dropped {
    Bytes,
    Count,
}

/// The files one run wrote, as the caps see them.
struct Run {
    files: usize,
    bytes: u64,
    /// Whether the run's total bytes are at least [`BIG_ARCHIVE_BYTES`].
    big: bool,
}

/// Which of `runs` (newest first) the caps keep, each whole: newest substantial small runs take
/// up to [`SMALL_RUN_RESERVE_BYTES`] (and the file count) first so gameplay archives survive when
/// offline warms alone would fill [`MAX_ARCHIVE_BYTES`]; big runs then take the remaining byte
/// budget, newest first; then further substantial small runs and fragments into whatever room
/// remains. Fragments never force a substantial small run out under the count cap (the newest
/// substantial is kept whatever its number). Returns, in the input order, `None` for a run kept
/// or why it is dropped. shortcut: the plan comes before loading, so a file Metal then refuses
/// (another GPU or OS) still took its share of the bytes and may have pushed out one that would
/// have fitted; it is deleted, so the next run plans without it.
fn keep_runs(runs: &[Run], max_bytes: u64, max_files: usize) -> Vec<Option<Dropped>> {
    keep_runs_reserved(runs, max_bytes, max_files, SMALL_RUN_RESERVE_BYTES)
}

fn keep_runs_reserved(runs: &[Run], max_bytes: u64, max_files: usize, small_reserve: u64) -> Vec<Option<Dropped>> {
    let mut out = vec![None; runs.len()];
    let mut claimed = vec![false; runs.len()];
    let mut total = 0u64;
    let mut small_files = 0usize;
    let mut full = false;
    // Newest gameplay / world-run archives before warms claim the whole byte cap.
    assign_small_runs(runs, &mut out, &mut claimed, &mut total, &mut small_files, &mut full, max_files, true, small_reserve.min(max_bytes), max_bytes);
    for (i, run) in runs.iter().enumerate().filter(|(_, run)| run.big) {
        if !total.checked_add(run.bytes).is_some_and(|t| t <= max_bytes) {
            out[i] = Some(Dropped::Bytes);
        } else {
            total += run.bytes;
        }
        claimed[i] = true;
    }
    // Substantial small runs first so a flood of tiny prewarm shards cannot take the file slots.
    assign_small_runs(runs, &mut out, &mut claimed, &mut total, &mut small_files, &mut full, max_files, true, max_bytes, max_bytes);
    assign_small_runs(runs, &mut out, &mut claimed, &mut total, &mut small_files, &mut full, max_files, false, max_bytes, max_bytes);
    out
}

fn assign_small_runs(
    runs: &[Run],
    out: &mut [Option<Dropped>],
    claimed: &mut [bool],
    total: &mut u64,
    small_files: &mut usize,
    full: &mut bool,
    max_files: usize,
    substantial: bool,
    limit: u64,
    max_bytes: u64,
) {
    for (i, run) in runs.iter().enumerate() {
        if run.big || claimed[i] {
            continue;
        }
        let is_fragment = run.bytes < FRAGMENT_ARCHIVE_BYTES;
        if is_fragment == substantial {
            continue;
        }
        *full |= *small_files > 0 && *small_files + run.files > max_files;
        if *full {
            out[i] = Some(Dropped::Count);
            claimed[i] = true;
        } else if total.checked_add(run.bytes).is_some_and(|t| t <= limit) {
            *total += run.bytes;
            *small_files += run.files;
            claimed[i] = true;
        } else if limit >= max_bytes {
            out[i] = Some(Dropped::Bytes);
            claimed[i] = true;
        }
        // Reserve full: leave unclaimed for the post-warm pass under the real cap.
    }
}

/// The run that wrote the archive file `name`: its name without the number of the write. The
/// first file of a run, and those of older builds, have none.
fn run_of<'a>(name: &'a str, prefix: &str) -> &'a str {
    let stem = name.strip_suffix(".metalarchive").unwrap_or(name);
    let Some(rest) = stem.strip_prefix(prefix).and_then(|s| s.strip_prefix('-')) else { return stem };
    // <secs>-<pid>-<seq>, then the write's number.
    match rest.match_indices('-').nth(2) {
        Some((at, _)) => &stem[..stem.len() - (rest.len() - at)],
        None => stem,
    }
}

/// [`keep_runs`] for `files` (newest written first), grouped by the run that wrote them: the files
/// of one run are kept or dropped together, and it is as new as its newest. A run whose total size
/// reaches [`BIG_ARCHIVE_BYTES`] counts as big so multi-shard offline warms (written under
/// [`MAX_WRITE`] in 50–80 MiB shards) stay protected ahead of small runs.
fn keep_files(files: &[(std::path::PathBuf, u64)], prefix: &str, max_bytes: u64, max_files: usize) -> Vec<Option<Dropped>> {
    let (mut names, mut runs): (Vec<&str>, Vec<Run>) = Default::default();
    let of: Vec<usize> = files
        .iter()
        .map(|(path, len)| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let name = run_of(name, prefix);
            let at = names.iter().position(|n| *n == name).unwrap_or_else(|| {
                names.push(name);
                runs.push(Run { files: 0, bytes: 0, big: false });
                runs.len() - 1
            });
            let run = &mut runs[at];
            run.files += 1;
            run.bytes = run.bytes.saturating_add(*len);
            run.big = run.bytes >= BIG_ARCHIVE_BYTES;
            at
        })
        .collect();
    let kept = keep_runs(&runs, max_bytes, max_files);
    of.into_iter().map(|run| kept[run]).collect()
}

/// The writer's pause after a round that left pipelines queued, instead of [`SAVE_EVERY`]: a cold
/// run queues pipelines faster than one round a [`SAVE_EVERY`] adds them, and the queue grew
/// (#217). Long enough for lookups to take the archive between rounds.
const BACKLOG_PAUSE: Duration = Duration::from_millis(50);

/// Every archive this process opened, for [`save_pipeline_archives`] at exit.
static OPEN: Mutex<Vec<std::sync::Weak<Archive>>> = Mutex::new(Vec::new());
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Same-run reuse when the on-disk / settled archive is not yet searchable (#108: pending, or
/// writer holding `changing` so `settled` leaves `adding` out) — without this the same crash key
/// is compiled again and queued twice.
static SESSION_HITS: AtomicU64 = AtomicU64::new(0);

/// Pipeline archive lookups since the start that found their entry, and those that missed: the
/// `from the archive` log line shows only lookups of 20 ms or more, which a hit rarely takes (#19).
pub fn archive_counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Same-run pipeline reuse that avoided a second Metal compile (see [`SESSION_HITS`]).
pub fn archive_session_hits() -> u64 {
    SESSION_HITS.load(Ordering::Relaxed)
}

/// Adds what every open archive still has queued, for at most about `budget` each, and writes
/// them: for the exit paths, since the title's archive is in a static that is never dropped, so
/// [`Drop`] never saves it (#217). `apps/baremetal` calls it from an `atexit` hook and, because a
/// fatal fault ends in `abort()`, from its fault and signal stops too.
pub fn save_pipeline_archives(budget: Duration) -> usize {
    let open: Vec<_> = OPEN.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect();
    open.iter().map(|a| a.save_within(budget)).sum()
}

/// `BAREMETAL_TRACE_ARCHIVE=1`: one line per writer round, with what was added and what is left.
fn trace_archive() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_TRACE_ARCHIVE"))
}

/// A pipeline queued for the archive: adds it, saying whether Metal took it. It is kept until it
/// is written, to be added to another archive if that write has to be split.
type Add = Box<dyn Fn(&ProtocolObject<dyn MTLBinaryArchive>) -> bool + Send>;
/// For tests: whether a write of this archive, of so many pipelines, fails as a crash would.
#[cfg(test)]
type Fault = Box<dyn Fn(&ProtocolObject<dyn MTLBinaryArchive>, usize) -> bool + Send>;
type List = NSArray<ProtocolObject<dyn MTLBinaryArchive>>;
/// Pipelines to write in one archive.
struct Part {
    /// Made when the first of `again` is added.
    archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    /// Those it holds.
    added: Vec<Add>,
    /// Those of a split archive still to be added to it.
    again: Vec<Add>,
}

impl Part {
    fn len(&self) -> usize {
        self.added.len() + self.again.len()
    }
}

pub(crate) struct Archive {
    dev: Dev,
    /// The files loaded at start-up.
    loaded: Retained<List>,
    /// What a lookup searches while the writer holds `changing`: the run's own archives no longer
    /// added to (written, or being written), newest first, then the files loaded. Until #108 it
    /// searched `loaded` alone, so while a backlog lasted (the writer holds `changing` nearly all
    /// the time) everything this run had made was missed, compiled again and queued twice. Only
    /// held to take or swap the list, never across a Metal call.
    settled: Mutex<Retained<List>>,
    /// The run's first file; the later ones have the number of their write after its name.
    path: std::path::PathBuf,
    /// Pipelines to add in the writer's next round, added by the writer alone: a compile never
    /// waits for a write (an add waited 4.5 s behind one, and the lookups behind the add with it).
    pending: Mutex<Vec<(&'static str, Add)>>,
    /// Held for writing while the writer adds or begins another archive, for reading by a lookup
    /// that searches the run's own archives; a lookup that finds it taken searches `settled`
    /// instead (all but the one being added to), so none waits for an add (a cold one can take as
    /// long as a compile, b538852f about 51 s; one took 44.6 s, #108). Guess: Apple does not say an
    /// archive may be added to while another thread uses it. The write does not take it: its
    /// archive is only looked in by then.
    changing: RwLock<Own>,
    /// Most pipelines of one write ([`MAX_WRITE`]).
    most: usize,
    /// The writes tried so far.
    writes: AtomicU32,
    /// Parts of split archives still to be written: the writer's, as `pending`'s adds are.
    parts: Mutex<Vec<Part>>,
    /// Lookups that found their pipeline, and those that did not.
    looked: [AtomicU32; 2],
    /// Of those, the lookups that found `changing` taken and searched `settled` (#108).
    looked_aside: [AtomicU32; 2],
    /// Cold miss: next writer round skips [`WRITE_EVERY`] so a first-sight compile hits disk.
    early_write: AtomicBool,
    /// Same-run PSOs by crash key: covers the gap between compile and a searchable archive entry.
    session_compute: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    session_render: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    session_mesh: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    #[cfg(test)]
    fault: Mutex<Option<Fault>>,
}

/// The run's own archives.
struct Own {
    /// Where pipelines are added: never written yet.
    adding: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    /// The pipelines added to it, and when the first was.
    added: Vec<Add>,
    since: Option<Instant>,
    /// The timed writes so far ([`DOUBLE_AFTER`]).
    timed: u32,
    /// What a lookup searches: `adding` first, then `Archive::settled`'s (those written before,
    /// then the files loaded).
    list: Retained<List>,
}

fn empty(dev: &Dev) -> Result<Retained<ProtocolObject<dyn MTLBinaryArchive>>, Retained<objc2_foundation::NSError>> {
    dev.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
}

// SAFETY: Metal's devices and archives may be used from any thread; `changing` orders the adds.
unsafe impl Send for Archive {}
// SAFETY: as above.
unsafe impl Sync for Archive {}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    /// The archive for this GPU, if libraries are kept on disk.
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        // Keep the regular library cache available on hosts where Metal cannot safely
        // open or populate a binary pipeline archive.
        if baremetal_core::env_on("BAREMETAL_NO_PIPELINE_ARCHIVE") {
            return None;
        }
        Self::open_in(dev, crate::disk::dir()?)
    }

    fn open_in(dev: &Dev, dir: &std::path::Path) -> Option<Arc<Archive>> {
        Self::open_in_capped(dev, dir, MAX_ARCHIVE_BYTES)
    }

    fn open_in_capped(dev: &Dev, dir: &std::path::Path, max_bytes: u64) -> Option<Arc<Archive>> {
        Self::open_in_limited(dev, dir, max_bytes, MAX_ARCHIVE_FILES)
    }

    fn open_in_limited(dev: &Dev, dir: &std::path::Path, max_bytes: u64, max_files: usize) -> Option<Arc<Archive>> {
        Self::open_in_most(dev, dir, max_bytes, max_files, MAX_WRITE)
    }

    fn open_in_most(dev: &Dev, dir: &std::path::Path, max_bytes: u64, max_files: usize, most: usize) -> Option<Arc<Archive>> {
        // #trap-archive-usage-lmdb: Metal's archiveUsage.db LMDB map is fixed 1 MiB and never trims.
        scrub_archive_usage(dir);
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let prefix = format!("pipelines-{}", &gpu[..8]);
        let now = SystemTime::now();
        let mut loaded = Vec::new();
        let files = archive_files(dir, &prefix, now);
        let kept = keep_files(&files, &prefix, max_bytes, max_files);
        for ((file, len), dropped) in files.into_iter().zip(kept) {
            let archive = dropped.is_none().then(|| {
                let d = MTLBinaryArchiveDescriptor::new();
                d.setUrl(Some(&url(&file)));
                dev.newBinaryArchiveWithDescriptor_error(&d).ok()
            });
            if let Some(Some(a)) = archive {
                // Not touched: every file that fits is loaded each run, so a stamp would tie them
                // all and the cap would then keep an arbitrary set rather than the newest.
                loaded.push(a);
            } else {
                if dropped == Some(Dropped::Bytes) {
                    eprintln!(
                        "metal: deleting pipeline archive {} ({} MiB): newer archives pass {} MiB",
                        file.display(),
                        len >> 20,
                        max_bytes >> 20,
                    );
                } else if dropped == Some(Dropped::Count) {
                    eprintln!(
                        "metal: deleting pipeline archive {} ({} MiB): keeping the newest runs' small archives, {} at most",
                        file.display(),
                        len >> 20,
                        max_files,
                    );
                }
                // Past the cap, or refused by Metal (another GPU or OS).
                let _ = std::fs::remove_file(&file);
            }
        }
        sweep_scratch(now);
        let adding = empty(dev).ok()?;
        let secs = now.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        static OPENED: AtomicU32 = AtomicU32::new(0);
        let n = OPENED.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{prefix}-{secs}-{}-{n}.metalarchive", std::process::id()));
        let list = NSArray::from_retained_slice(&[std::slice::from_ref(&adding), &loaded].concat());
        let loaded = NSArray::from_retained_slice(&loaded);
        let own = Own { adding, added: Vec::new(), since: None, timed: 0, list };
        let archive = Arc::new(Archive {
            dev: dev.clone(),
            settled: Mutex::new(loaded.clone()),
            loaded,
            path,
            pending: Mutex::default(),
            changing: RwLock::new(own),
            most,
            writes: AtomicU32::new(0),
            parts: Mutex::default(),
            looked: Default::default(),
            looked_aside: Default::default(),
            early_write: AtomicBool::new(false),
            session_compute: Mutex::default(),
            session_render: Mutex::default(),
            session_mesh: Mutex::default(),
            #[cfg(test)]
            fault: Mutex::default(),
        });
        let weak = Arc::downgrade(&archive);
        {
            // Archives dropped since (tests open many) leave dead entries: drop them here.
            let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
            open.retain(|w| w.strong_count() > 0);
            open.push(weak.clone());
        }
        let _ = std::thread::Builder::new().name("pipeline-archive".into()).spawn(move || {
            let mut left = 0;
            let mut logged = [0; 4];
            loop {
                // A round that left pipelines queued goes again at once, nearly (#217).
                std::thread::sleep(if left > 0 { BACKLOG_PAUSE } else { SAVE_EVERY });
                let Some(a) = weak.upgrade() else { return };
                let wait = if a.early_write.swap(false, Ordering::Relaxed) {
                    Duration::ZERO
                } else {
                    write_every()
                };
                left = a.round(SAVE_EVERY, wait);
                let looked = a.looked_counts();
                if trace_archive() && looked != logged {
                    eprintln!(
                        "metal: pipeline archive lookups so far: {} found, {} not, {} files loaded; while the writer added: {} found, {} not",
                        looked[0],
                        looked[1],
                        a.loaded.count(),
                        looked[2],
                        looked[3],
                    );
                    logged = looked;
                }
            }
        });
        Some(archive)
    }

    /// What `make` makes once `archives` has named the archives to search: the run's own one too,
    /// unless the writer is adding to it just then.
    fn lookup<P>(&self, archives: impl FnOnce(&List), make: impl FnOnce() -> Option<P>) -> Option<P> {
        let (found, aside) = self.search(archives, make);
        let k = usize::from(found.is_none());
        self.looked[k].fetch_add(1, Ordering::Relaxed);
        if aside {
            self.looked_aside[k].fetch_add(1, Ordering::Relaxed);
        }
        (if found.is_some() { &HITS } else { &MISSES }).fetch_add(1, Ordering::Relaxed);
        found
    }

    /// Lookups found and not, then those of them made while the writer held `changing`.
    fn looked_counts(&self) -> [u32; 4] {
        [&self.looked[0], &self.looked[1], &self.looked_aside[0], &self.looked_aside[1]].map(|n| n.load(Ordering::Relaxed))
    }

    /// What `make` makes, and whether the writer held `changing`, so that the archive being added
    /// to was left out.
    fn search<P>(&self, archives: impl FnOnce(&List), make: impl FnOnce() -> Option<P>) -> (Option<P>, bool) {
        let reading = match self.changing.try_read() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        let settled;
        let list = match &reading {
            Some(own) => &own.list,
            None => {
                settled = self.settled.lock().unwrap_or_else(|e| e.into_inner()).clone();
                &settled
            }
        };
        // No files loaded, nothing written yet and the run's own archive being added to: nothing
        // to search, so the miss is known. Apple doesn't say what `FailOnBinaryArchiveMiss` does
        // with an empty list; if it compiled, the caller would take the result for a hit and never
        // queue it (#217).
        if list.count() == 0 {
            return (None, reading.is_none());
        }
        archives(list);
        (make(), reading.is_none())
    }

    /// Queues the pipeline of `d` for the next write; `add` puts it in the archive.
    fn queue<D: objc2::Message + 'static>(&self, what: &'static str, d: Retained<D>, add: fn(&ProtocolObject<dyn MTLBinaryArchive>, &D) -> bool) {
        let d = Sendable(d);
        let add: Add = Box::new(move |a| {
            let d = &d;
            add(a, &d.0)
        });
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).push((what, add));
    }

    /// The pipeline of `d`: from the session or archive, else compiled and added.
    /// Fragment-less render PSOs still compile; archive add is skipped (MacBox #44).
    pub(crate) fn render(
        self: &Arc<Self>,
        dev: &Dev,
        d: &MTLRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let started = Instant::now();
        let sk = render_session_key(d, crash_key);
        if let Some(p) = self.session_get(&self.session_render, &sk) {
            note(started, "render pipeline from the session");
            return Ok(p);
        }
        if let Some(p) = self.lookup(
            |l| d.setBinaryArchives(Some(l)),
            || dev.newRenderPipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::FailOnBinaryArchiveMiss, None).ok(),
        ) {
            self.session_put(&self.session_render, &sk, p.clone());
            note(started, "render pipeline from the archive");
            return Ok(p);
        }
        // No archive to look in this time: the miss is known, and the compile would read the
        // archive without holding `changing`.
        d.setBinaryArchives(None);
        let archive_ok = d.fragmentFunction().is_some();
        let add = |a: &ProtocolObject<dyn MTLBinaryArchive>, d: &MTLRenderPipelineDescriptor| a.addRenderPipelineFunctionsWithDescriptor_error(d).is_ok();
        let kept = if archive_ok {
            self.keep_late("render", objc2_foundation::NSCopying::copy(d), add)
        } else {
            Box::new(|| {})
        };
        let p = compile_render(dev, d, crash_key, Some(kept))?;
        self.session_put(&self.session_render, &sk, p.clone());
        if archive_ok {
            self.queue("render pipeline added to the archive", objc2_foundation::NSCopying::copy(d), add);
            // Skip WRITE_EVERY so a mid-session replace can load what this run just paid for.
            self.early_write.store(true, Ordering::Relaxed);
        }
        Ok(p)
    }

    /// As [`Self::render`], for a mesh pipeline. Without this each run compiled every mesh pipeline
    /// again on the frame that first draws with it: seconds each at the first frame of the world.
    /// Fragment-less mesh PSOs still compile; archive add is skipped (MacBox #44).
    pub(crate) fn mesh(self: &Arc<Self>, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
        let started = Instant::now();
        let sk = mesh_session_key(d, crash_key);
        if let Some(p) = self.session_get(&self.session_mesh, &sk) {
            note(started, "mesh pipeline from the session");
            return Ok(p);
        }
        if let Some(p) = self.archived_mesh(dev, d) {
            self.session_put(&self.session_mesh, &sk, p.clone());
            note(started, "mesh pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let archive_ok = d.fragmentFunction().is_some();
        let add = |a: &ProtocolObject<dyn MTLBinaryArchive>, d: &MTLMeshRenderPipelineDescriptor| a.addMeshRenderPipelineFunctionsWithDescriptor_error(d).is_ok();
        let kept = if archive_ok {
            self.keep_late("mesh", objc2_foundation::NSCopying::copy(d), add)
        } else {
            Box::new(|| {})
        };
        let p = compile_mesh(dev, d, crash_key, Some(kept))?;
        self.session_put(&self.session_mesh, &sk, p.clone());
        if archive_ok {
            self.queue("mesh pipeline added to the archive", objc2_foundation::NSCopying::copy(d), add);
            self.early_write.store(true, Ordering::Relaxed);
        }
        Ok(p)
    }

    fn archived_mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Option<RenderPso> {
        self.lookup(
            |l| d.setBinaryArchives(Some(l)),
            || dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, MTLPipelineOption::FailOnBinaryArchiveMiss, None).ok(),
        )
    }

    /// As [`Self::render`], for a compute function.
    pub(crate) fn compute(
        self: &Arc<Self>,
        dev: &Dev,
        d: &MTLComputePipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let started = Instant::now();
        let sk = compute_session_key(d, crash_key);
        if let Some(p) = self.session_get(&self.session_compute, &sk) {
            note(started, "compute pipeline from the session");
            return Ok(p);
        }
        if let Some(p) = self.lookup(
            |l| d.setBinaryArchives(Some(l)),
            || dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::FailOnBinaryArchiveMiss, None).ok(),
        ) {
            self.session_put(&self.session_compute, &sk, p.clone());
            note(started, "compute pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let add = |a: &ProtocolObject<dyn MTLBinaryArchive>, d: &MTLComputePipelineDescriptor| a.addComputePipelineFunctionsWithDescriptor_error(d).is_ok();
        let kept = self.keep_late("compute", objc2_foundation::NSCopying::copy(d), add);
        let p = compile_compute(dev, d, crash_key, Some(kept))?;
        self.session_put(&self.session_compute, &sk, p.clone());
        self.queue("compute pipeline added to the archive", objc2_foundation::NSCopying::copy(d), add);
        // First-sight miss: skip WRITE_EVERY so the next open / mid-session replace can hit.
        self.early_write.store(true, Ordering::Relaxed);
        Ok(p)
    }

    fn session_get<P: Clone>(&self, map: &Mutex<HashMap<String, P>>, key: &str) -> Option<P> {
        let hit = map.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned()?;
        SESSION_HITS.fetch_add(1, Ordering::Relaxed);
        Some(hit)
    }

    fn session_put<P>(&self, map: &Mutex<HashMap<String, P>>, key: &str, p: P) {
        map.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_owned(), p);
    }

    #[cfg(test)]
    fn clear_session(&self) {
        self.session_compute.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.session_render.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.session_mesh.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// What adds the pipeline of `d` to the archive once a compile that passed `COMPILE_DEADLINE`
    /// ends without an error: it is refused for this run, and the next run finds it here instead
    /// of compiling it cold again and refusing it again (compute b538852f58c99307 compiles in about
    /// 51 s cold on an M5 Pro, and in the world, beside other compiles, over 60 s; #43).
    fn keep_late<D: objc2::Message + 'static>(
        self: &Arc<Self>,
        what: &'static str,
        d: Retained<D>,
        add: fn(&ProtocolObject<dyn MTLBinaryArchive>, &D) -> bool,
    ) -> Kept {
        let job = Sendable((Arc::downgrade(self), d));
        Box::new(move || {
            let job = job;
            let (archive, d) = job.0;
            // A backend dropped since has written its archive; nothing to add to.
            let Some(a) = archive.upgrade() else { return };
            a.queue("late pipeline added to the archive", d, add);
            eprintln!("metal: a {what} pipeline that compiled past its deadline is kept in the archive for the next run");
        })
    }

    /// Adds every queued pipeline and writes every one not yet written.
    fn save(&self) {
        let _ = self.flush_now();
    }

    /// Commits every queued PSO to disk now (temp `serializeToURL:` + atomic rename).
    pub fn flush_now(&self) -> usize {
        self.save_within(Duration::MAX)
    }

    /// Adds the queued pipelines for at most about `budget`, and writes every one added and not
    /// yet written. Returns how many are still queued.
    fn save_within(&self, budget: Duration) -> usize {
        self.round(budget, Duration::ZERO)
    }

    /// Adds the queued pipelines for at most about `budget`, the writes of full archives included
    /// (the rest stay queued, so a burst of new pipelines does not put the last write off without
    /// bound), then writes those added and not yet written once the first of them has waited
    /// `wait`. Parts of archives split before go first. A split goes on for [`SPLIT_FOR`], and what
    /// is left for the next round; with no `wait` (an exit), it goes on for
    /// `budget`, and what is left is lost. Returns how many pipelines are still queued or in parts.
    fn round(&self, budget: Duration, wait: Duration) -> usize {
        // One writer at a time: the temporary name is the process's, and only the writer adds.
        static WRITING: Mutex<()> = Mutex::new(());
        let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
        let mut queued = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner())).into_iter();
        let begun = Instant::now();
        let exit = wait.is_zero();
        let until = || match exit {
            true => begun.checked_add(budget),
            false => Instant::now().checked_add(SPLIT_FOR.min(budget)),
        };
        let parts = std::mem::take(&mut *self.parts.lock().unwrap_or_else(|e| e.into_inner()));
        self.write_out(parts, until(), exit);
        let mut left = 0;
        if queued.len() > 0 {
            let mut took = 0usize;
            while queued.len() > 0 {
                let mut own = self.changing.write().unwrap_or_else(|e| e.into_inner());
                for (what, add) in queued.by_ref() {
                    let started = Instant::now();
                    if add(&own.adding) {
                        own.added.push(add);
                        own.since.get_or_insert(started);
                    }
                    took += 1;
                    note(started, what);
                    if own.added.len() >= self.most || begun.elapsed() >= budget {
                        break;
                    }
                }
                let full = own.added.len() >= self.most;
                drop(own);
                if full {
                    self.write(Duration::ZERO, until(), exit);
                }
                if begun.elapsed() >= budget {
                    break;
                }
            }
            // What is left goes back ahead of what was queued meanwhile.
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let later = std::mem::take(&mut *pending);
            pending.extend(queued.chain(later));
            left = pending.len();
            drop(pending);
            if trace_archive() {
                eprintln!("metal: pipeline archive round: added {took} in {} ms (with the writes of full archives), {left} still queued", begun.elapsed().as_millis());
            }
        }
        self.write(wait, until(), exit);
        left + self.parts.lock().unwrap_or_else(|e| e.into_inner()).iter().map(Part::len).sum::<usize>()
    }

    /// Begins another archive to add to, if the first pipeline added to this one has waited `wait`
    /// (doubled after enough timed writes, [`DOUBLE_AFTER`]), and writes this one ([`Self::write_out`]), once: it is only looked in from here on (see the
    /// top of this file). Called by the one writer.
    fn write(&self, wait: Duration, until: Option<Instant>, exit: bool) {
        let mut own = self.changing.write().unwrap_or_else(|e| e.into_inner());
        let doubled = wait.saturating_mul(1 << (own.timed / DOUBLE_AFTER).min(MAX_DOUBLINGS));
        if own.since.is_none_or(|since| since.elapsed() < doubled) {
            return;
        }
        // Until there is another to add to, this one is not written.
        let next = match empty(&self.dev) {
            Ok(next) => next,
            Err(e) => {
                eprintln!("metal: no new pipeline archive could be made ({})", e.localizedDescription());
                return;
            }
        };
        let mut list = own.list.to_vec();
        // The one added to so far is only looked in from here on, so a lookup searches it while
        // the writer adds to the next one too (#108).
        *self.settled.lock().unwrap_or_else(|e| e.into_inner()) = NSArray::from_retained_slice(&list);
        list.insert(0, next.clone());
        own.list = NSArray::from_retained_slice(&list);
        let full = std::mem::replace(&mut own.adding, next);
        let added = std::mem::take(&mut own.added);
        own.since = None;
        own.timed += u32::from(!wait.is_zero());
        drop(own);
        let started = Instant::now();
        self.write_out(vec![Part { archive: Some(full), added, again: Vec::new() }], until, exit);
        note(started, "pipeline archive written");
    }

    /// Writes each archive of `todo` (one made here for a part of a split archive, which has none),
    /// with the pipelines it holds, to a file of its own. If that crashes Metal's compiler service
    /// (too big, or a pipeline it cannot write), each half goes into a new archive and is written
    /// the same way, down to one pipeline. The first is always begun; past `until` no other is, and
    /// no more pipelines are added again. A part not whole then is kept with its archive for the
    /// next round, as the others are (so slow adds do not make small files); at an `exit` what it
    /// holds is written, and the rest lost. Those that could not be written are lost for later
    /// runs, which add them again.
    fn write_out(&self, mut todo: Vec<Part>, until: Option<Instant>, exit: bool) {
        let late = || until.is_some_and(|until| Instant::now() >= until);
        let mut first = true;
        while let Some(part) = todo.pop() {
            if !std::mem::take(&mut first) && late() {
                todo.push(part);
                break;
            }
            let Part { archive, mut added, again } = part;
            let archive = match archive.map_or_else(|| empty(&self.dev), Ok) {
                Ok(archive) => archive,
                Err(e) => {
                    eprintln!("metal: {} pipelines could not be written: no new pipeline archive ({})", again.len(), e.localizedDescription());
                    continue;
                }
            };
            let (mut again, mut refused) = (again.into_iter(), 0);
            for add in again.by_ref() {
                if add(&archive) {
                    added.push(add);
                } else {
                    refused += 1;
                }
                if late() {
                    break;
                }
            }
            if refused > 0 {
                eprintln!("metal: {refused} pipelines of a split archive were not added again");
            }
            let again: Vec<Add> = again.collect();
            if !again.is_empty() {
                if !exit {
                    todo.push(Part { archive: Some(archive), added, again });
                    break;
                }
                todo.push(Part { archive: None, added: Vec::new(), again });
            }
            if added.is_empty() {
                continue;
            }
            let Err((path, e)) = self.write_file(&archive, added.len()) else { continue };
            let splits = added.len() > 1 && is_compiler_crash(&e);
            if splits {
                if trace_archive() {
                    eprintln!("metal: pipeline archive write of {} pipelines failed and is split ({e})", added.len());
                }
                let rest = added.split_off(added.len() / 2);
                todo.extend([rest, added].map(|again| Part { archive: None, added: Vec::new(), again }));
            } else {
                eprintln!("metal: {} pipelines could not be written to {} ({e})", added.len(), path.display());
            }
        }
        if exit && !todo.is_empty() {
            let lost: usize = todo.iter().map(Part::len).sum();
            eprintln!("metal: {lost} pipelines of split archives could not be written before the exit");
        } else {
            let mut parts = self.parts.lock().unwrap_or_else(|e| e.into_inner());
            parts.extend(todo);
        }
    }

    /// Writes `archive` to a `*.<pid>.tmp` then renames into place ([`Scratch`] serialises writers).
    fn write_file(&self, archive: &ProtocolObject<dyn MTLBinaryArchive>, pipelines: usize) -> Result<(), (std::path::PathBuf, String)> {
        let started = Instant::now();
        let number = self.writes.fetch_add(1, Ordering::Relaxed);
        let path = match number {
            0 => self.path.clone(),
            n => {
                let stem = self.path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
                self.path.with_file_name(format!("{stem}-{n}.metalarchive"))
            }
        };
        #[cfg(test)]
        if self.fault.lock().unwrap().as_ref().is_some_and(|fault| fault(archive, pipelines)) {
            return Err((path, "XPC_ERROR_CONNECTION_INTERRUPTED, made by a test".into()));
        }
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let scratch = Scratch::lock();
        let written = match archive.serializeToURL_error(&url(&tmp)) {
            Ok(()) => {
                let len = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
                // Empty / header-only files still burn a slot under the 64-file cap (v412).
                if len < MIN_WRITE_ARCHIVE_BYTES {
                    let _ = std::fs::remove_file(&tmp);
                    Ok(())
                } else {
                    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
                }
            }
            Err(e) => Err(e.localizedDescription().to_string()),
        };
        drop(scratch);
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err((path, e));
        }
        if trace_archive() {
            eprintln!("metal: pipeline archive write: {pipelines} pipelines in {} ms, write {number}", started.elapsed().as_millis());
        }
        Ok(())
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        // Exit / `Offline` teardown only: the live run queues on `pipeline-archive` and never
        // calls `flush_now` from the submit thread (lookups use `try_read` + `settled`).
        let _ = self.flush_now();
    }
}

/// Delete `archiveUsage.db` (+ `-lock`) when larger than 768 KiB (#trap-archive-usage-lmdb).
const ARCHIVE_USAGE_SCRUB_BYTES: u64 = 768 * 1024;

fn scrub_archive_usage(dir: &std::path::Path) {
    let db = dir.join("archiveUsage.db");
    let Ok(meta) = std::fs::metadata(&db) else {
        return;
    };
    if meta.len() <= ARCHIVE_USAGE_SCRUB_BYTES {
        return;
    }
    let kib = meta.len() >> 10;
    let _ = std::fs::remove_file(&db);
    let lock = dir.join("archiveUsage.db-lock");
    if lock.exists() {
        let _ = std::fs::remove_file(&lock);
    }
    eprintln!("metal: removed archiveUsage.db ({kib} KiB > 768 KiB) before opening pipeline archives");
}

/// How long a render pipeline may compile before it is refused for this run. Metal's compiler
/// service crashes on some pipelines, and Metal retries before it reports the crash: about 30 s a
/// pipeline on macOS 15 (0.7 s on macOS 27), on the frame. A normal compile takes well under this.
/// A pipeline that compiles slower than this is refused for the run; when its compile ends
/// without an error it is kept in the archive (`Archive::keep_late`), so the next run has it.
/// It was 10 s while the frame's thread waited for it. Compiles now run side by side on the
/// `pipeline-compile` threads, where a cold world frame's took up to 15 s each, and the frame
/// waits for them only inside its own budget (`metal::within`).
const COMPILE_DEADLINE: Duration = Duration::from_secs(60);

type RenderPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputePso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Run on the compile's own thread once a compile that passed its deadline ends without an error.
pub(crate) type Kept = Box<dyn FnOnce() + Send>;

/// Metal objects handed to the compile thread: Metal's devices, descriptors and pipeline states
/// may be used from any thread.
pub(crate) struct Sendable<T>(pub(crate) T);
// SAFETY: as above; only the compile thread uses them once moved.
unsafe impl<T> Send for Sendable<T> {}

/// Tracks cumulative core-time spent waiting on out-of-process `MTLCompilerService` pipeline
/// compiles, including compiles currently in flight across a sampling boundary, so the host CPU
/// monitor (`baremetal_gpu::native::cpu_watch`) does not mistake our own XPC shader compiles for
/// unrelated CPU load.
#[derive(Default)]
struct CompileClock {
    in_flight: usize,
    since: Option<Instant>,
    elapsed_ns: u64,
}

impl CompileClock {
    fn advance(&mut self, now: Instant) {
        if let Some(prev) = self.since.replace(now)
            && self.in_flight > 0
        {
            let dt = now.saturating_duration_since(prev).as_nanos() as u64;
            self.elapsed_ns = self
                .elapsed_ns
                .saturating_add(dt.saturating_mul(self.in_flight as u64));
        }
    }

    fn enter(&mut self, now: Instant) {
        self.advance(now);
        self.in_flight += 1;
    }

    fn leave(&mut self, now: Instant) {
        self.advance(now);
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    fn total(&mut self, now: Instant) -> Duration {
        self.advance(now);
        Duration::from_nanos(self.elapsed_ns)
    }
}

static COMPILE_CLOCK: std::sync::Mutex<CompileClock> = std::sync::Mutex::new(CompileClock {
    in_flight: 0,
    since: None,
    elapsed_ns: 0,
});

/// Counts a compile thread's wall time while inside a Metal pipeline compile call: in-process CPU
/// inside that call is also in `getrusage(RUSAGE_SELF)`, and a compile that never returns past
/// [`COMPILE_DEADLINE`] keeps counting as one busy core, both erring toward making `cpu_watch`
/// quieter rather than false-warning.
struct CompileSpan;

impl CompileSpan {
    fn enter() -> Self {
        COMPILE_CLOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .enter(Instant::now());
        Self
    }
}

impl Drop for CompileSpan {
    fn drop(&mut self) {
        COMPILE_CLOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .leave(Instant::now());
    }
}

/// Cumulative core-time spent in Metal XPC pipeline compiles by this process, including any
/// compiles still in flight at the moment of the call.
pub fn compile_cpu_time() -> Duration {
    COMPILE_CLOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .total(Instant::now())
}

fn compile_with_deadline<P: 'static>(
    what: &str,
    crash_key: &str,
    kept: Option<Kept>,
    compile: impl FnOnce() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    compile_within(COMPILE_DEADLINE, what, crash_key, kept, compile)
}

fn compile_within<P: 'static>(
    deadline: Duration,
    what: &str,
    crash_key: &str,
    kept: Option<Kept>,
    compile: impl FnOnce() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    let job = move || {
        let _compiling = CompileSpan::enter();
        Sendable(compile())
    };
    let late_key = crash_key.to_owned();
    let started = Instant::now();
    let made = with_deadline(deadline, job, move |r| {
        remember_crash(&r.0, &late_key);
        if let (Ok(_), Some(kept)) = (&r.0, kept) {
            kept();
        }
    });
    note(started, what);
    let Some(Sendable(r)) = made else {
        return Err(format!(
            "Metal's compiler took over {} s (refused for this run; a crash is remembered when it ends)",
            deadline.as_secs()
        ));
    };
    remember_crash(&r, crash_key);
    r
}

/// Compiles the render pipeline `d` on a thread of its own, waiting at most `COMPILE_DEADLINE`.
/// A compile that ends in a compiler crash, in time or after, is remembered under `crash_key`
/// ([`crate::disk::remember_crash`]), so later runs refuse it at once; one that ends without an
/// error after the deadline runs `kept`.
pub(crate) fn compile_render(dev: &Dev, d: &MTLRenderPipelineDescriptor, crash_key: &str, kept: Option<Kept>) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("render pipeline compiled", crash_key, kept, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithDescriptor_error(d)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a mesh render pipeline descriptor.
pub(crate) fn compile_mesh(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str, kept: Option<Kept>) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("mesh pipeline compiled", crash_key, kept, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a compute pipeline descriptor.
pub(crate) fn compile_compute(dev: &Dev, d: &MTLComputePipelineDescriptor, crash_key: &str, kept: Option<Kept>) -> Result<ComputePso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("compute pipeline compiled", crash_key, kept, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// Whether `error`, the text of a pipeline that would not compile, is Metal's compiler dying on
/// the pipeline (its service crashed and the compile was retried, or it reported an internal
/// error) rather than a shader or a pipeline state the host cannot run. The first kind is the
/// pipeline's fault and worth remembering and retrying later; the second is the translation's.
pub fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || error.contains("Compiler encountered an internal error")
}

/// Logs slow pipeline work, as `msc` does a slow conversion: the frame's thread waits for it.
fn note(started: Instant, what: &str) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!("metal: {what}: {ms} ms");
    }
}

/// Session map key. Production compute crash keys are already DXIL-unique; the name guards tests
/// that reuse a shared crash-key string across different kernels.
fn compute_session_key(d: &MTLComputePipelineDescriptor, crash_key: &str) -> String {
    let name = d.computeFunction().map(|f| f.name().to_string()).unwrap_or_default();
    format!("{crash_key}\0{name}")
}

fn render_session_key(d: &MTLRenderPipelineDescriptor, crash_key: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(crash_key.as_bytes());
    if let Some(f) = d.vertexFunction() {
        h.update(f.name().to_string().as_bytes());
    }
    if let Some(f) = d.fragmentFunction() {
        h.update(f.name().to_string().as_bytes());
    }
    // SAFETY: colour attachment 0 always exists on the descriptor object.
    let fmt = unsafe { d.colorAttachments().objectAtIndexedSubscript(0).pixelFormat() };
    h.update(&fmt.0.to_le_bytes());
    h.finalize().to_hex().to_string()
}

fn mesh_session_key(d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(crash_key.as_bytes());
    if let Some(f) = d.meshFunction() {
        h.update(f.name().to_string().as_bytes());
    }
    if let Some(f) = d.fragmentFunction() {
        h.update(f.name().to_string().as_bytes());
    }
    // SAFETY: colour attachment 0 always exists on the descriptor object.
    let fmt = unsafe { d.colorAttachments().objectAtIndexedSubscript(0).pixelFormat() };
    h.update(&fmt.0.to_le_bytes());
    h.finalize().to_hex().to_string()
}

fn remember_crash<T>(r: &Result<T, String>, key: &str) {
    if let Err(e) = r
        && is_compiler_crash(e)
    {
        crate::disk::remember_crash(key.as_bytes());
    }
}

/// `f`'s result if it comes within `deadline`; else `None`, and `late` gets it when it comes.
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
            // The result may have been sent between the timeout and the flag.
            rx.try_recv().ok()
        }
    }
}

/// Numeric `(secs, seq)` parsed from `pipelines-<gpu>-<secs>-<pid>-<seq>.metalarchive` (`(0, 0)`
/// for the old shared `pipelines-<gpu>.metalarchive`), so equal-mtime ties order newer names first
/// even when `secs` or `seq` changes digit count.
fn archive_name_key(name: &str, prefix: &str) -> (u64, u32) {
    let Some(rest) = name
        .strip_prefix(prefix)
        .and_then(|s| s.strip_prefix('-'))
        .and_then(|s| s.strip_suffix(".metalarchive"))
    else {
        return (0, 0);
    };
    let mut parts = rest.split('-');
    let secs = parts.next().and_then(|p| p.parse::<u64>().ok()).unwrap_or(0);
    let _pid = parts.next();
    let seq = parts.next().and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
    (secs, seq)
}

/// The pipeline archives of this GPU in `dir`, written most recently first (two written in the
/// same tick by `(secs, seq)` from `<prefix>-<secs>-<pid>-<seq>.metalarchive`, with the old shared
/// `<prefix>.metalarchive` oldest), with their sizes. Each
/// run writes the pipelines it compiled to a file of its own and reads every file: while all runs
/// rewrote one shared file from what they had loaded, a long offline warm (`translate --cache`)
/// and the game runs beside it kept replacing each other's pipelines, and the warm's file passed
/// the old 512 MiB cap, so the next run deleted it and compiled everything cold. Temporary files
/// left by a run killed while writing are deleted after an hour.
fn archive_files(dir: &std::path::Path, prefix: &str, now: SystemTime) -> Vec<(std::path::PathBuf, u64)> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let meta = e.metadata().ok()?;
            let used = meta.modified().ok()?;
            if !name.starts_with(prefix) {
                return None;
            }
            if name.ends_with(".tmp") {
                if now.duration_since(used).is_ok_and(|age| age > SCRATCH_KEPT) {
                    let _ = std::fs::remove_file(e.path());
                }
                return None;
            }
            let (secs, seq) = archive_name_key(&name, prefix);
            name.ends_with(".metalarchive")
                .then(|| (used, secs, seq, e.path(), meta.len()))
        })
        .collect();
    files.sort_by(|a, b| (b.0, b.1, b.2, &b.3).cmp(&(a.0, a.1, a.2, &a.3)));
    files.into_iter().map(|(_, _, _, p, len)| (p, len)).collect()
}

/// Metal leaves a folder (`gpuarchiver-XXXXXX`, hundreds of MB for a world's archive) under the
/// user's cache folder for every archive it writes, and never deletes it: with a write every
/// [`SAVE_EVERY`], runs filled the disk (over 200 GB in a day). Guess: the folder is only scratch
/// for the write, as nothing reads it once the write is done (an archive written, its folder
/// deleted and written again still loads and hits; tested below).
const SCRATCH_KEPT: Duration = Duration::from_secs(60 * 60);

/// `<user cache folder>/<bundle id>/com.apple.gpuarchiver`, held for writing by our processes
/// (a lock file beside it): what appears in it during a write is that write's, and deleted.
struct Scratch {
    dir: std::path::PathBuf,
    before: std::collections::HashSet<std::ffi::OsString>,
    _lock: Option<std::fs::File>,
}

impl Scratch {
    fn dir() -> Option<std::path::PathBuf> {
        let mut buf = [0u8; 1024];
        // SAFETY: `buf` is writable for its length.
        let n = unsafe { libc::confstr(libc::_CS_DARWIN_USER_CACHE_DIR, buf.as_mut_ptr().cast(), buf.len()) };
        if n == 0 || n > buf.len() {
            return None;
        }
        let mut dir = std::path::PathBuf::from(std::ffi::OsStr::from_bytes(&buf[..n - 1]));
        if let Some(id) = objc2_foundation::NSBundle::mainBundle().bundleIdentifier() {
            dir.push(id.to_string());
        }
        Some(dir.join("com.apple.gpuarchiver"))
    }

    fn names(dir: &std::path::Path) -> std::collections::HashSet<std::ffi::OsString> {
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name())
            .filter(|n| n.to_string_lossy().starts_with("gpuarchiver-"))
            .collect()
    }

    fn lock() -> Option<Scratch> {
        let dir = Self::dir()?;
        let parent = dir.parent()?;
        let _ = std::fs::create_dir_all(parent);
        let lock = std::fs::File::create(parent.join("baremetal-gpuarchiver.lock")).ok();
        if let Some(f) = &lock {
            // SAFETY: `f` is an open file.
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
        }
        Some(Scratch { before: Self::names(&dir), dir, _lock: lock })
    }
}

/// The write folders [`Scratch`] deleted, for the tests: another process may write its own folders
/// into the same place meanwhile, so counting the folder can not tell.
#[cfg(test)]
static DELETED: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

impl Drop for Scratch {
    fn drop(&mut self) {
        for name in Self::names(&self.dir).difference(&self.before) {
            let p = self.dir.join(name);
            let _ = std::fs::remove_dir_all(&p);
            #[cfg(test)]
            DELETED.lock().unwrap_or_else(|e| e.into_inner()).push(p);
        }
    }
}

/// Deletes write folders over [`SCRATCH_KEPT`] old: left by builds before this one, or by a run
/// killed while writing.
fn sweep_scratch(now: SystemTime) {
    let Some(scratch) = Scratch::lock() else { return };
    for name in &scratch.before {
        let p = scratch.dir.join(name);
        if std::fs::metadata(&p).and_then(|m| m.modified()).is_ok_and(|t| now.duration_since(t).is_ok_and(|age| age > SCRATCH_KEPT)) {
            let _ = std::fs::remove_dir_all(p);
        }
    }
    // Nothing was written: `Drop` finds no new folder.
}

fn url(p: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn test_device() -> Option<Dev> {
        crate::msc::test_resource(MTLCreateSystemDefaultDevice().ok_or("no Metal device"))
    }

    #[test]
    fn scrub_archive_usage_keeps_small_db_and_removes_over_768_kib() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("archiveUsage.db");
        let lock = dir.path().join("archiveUsage.db-lock");

        std::fs::write(&db, vec![0u8; 768 * 1024]).unwrap();
        scrub_archive_usage(dir.path());
        assert!(db.exists(), "exactly 768 KiB stays");

        std::fs::write(&db, vec![0u8; 100]).unwrap();
        scrub_archive_usage(dir.path());
        assert!(db.exists(), "small db stays");

        std::fs::write(&db, vec![0u8; 768 * 1024 + 1]).unwrap();
        std::fs::write(&lock, b"").unwrap();
        scrub_archive_usage(dir.path());
        assert!(!db.exists(), "over-threshold db removed");
        assert!(!lock.exists(), "lock removed with over-threshold db");

        scrub_archive_usage(dir.path());
        assert!(!db.exists(), "missing db is a no-op");
    }

    #[test]
    fn fragment_less_render_and_mesh_pipelines_skip_archive_queue() {
        let Some(dev) = test_device() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();

        // Rasterization off requires a void vertex return (Metal rejects float4).
        let vs = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex void v_main(uint vid [[vertex_id]]) {}
        "#;
        let library = dev
            .newLibraryWithSource_options_error(&NSString::from_str(vs), None)
            .expect("vertex-only library");
        let d = MTLRenderPipelineDescriptor::new();
        // SAFETY: vertex-only; rasterization off so Metal accepts a nil fragment.
        unsafe {
            d.setVertexFunction(library.newFunctionWithName(&NSString::from_str("v_main")).as_deref());
            d.setRasterizationEnabled(false);
        }
        assert!(d.fragmentFunction().is_none());
        let before = a.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
        a.render(&dev, &d, "fragment-less-render").expect("compile without fragment");
        assert_eq!(
            a.pending.lock().unwrap_or_else(|e| e.into_inner()).len(),
            before,
            "MacBox #44: fragment-less render must not queue for MTLBinaryArchive"
        );

        let mesh_src = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Corner { float4 position [[position]]; };
            using Triangle = metal::mesh<Corner, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void test_mesh(Triangle out) {
                out.set_primitive_count(0);
            }
        "#;
        let mesh_lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(mesh_src), None)
            .expect("mesh-only library");
        let md = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: mesh with nil fragment (depth-only / no colour).
        unsafe {
            md.setMeshFunction(mesh_lib.newFunctionWithName(&NSString::from_str("test_mesh")).as_deref());
            md.setRasterizationEnabled(false);
        }
        assert!(md.fragmentFunction().is_none());
        let before = a.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
        a.mesh(&dev, &md, "fragment-less-mesh").expect("compile mesh without fragment");
        assert_eq!(
            a.pending.lock().unwrap_or_else(|e| e.into_inner()).len(),
            before,
            "MacBox #44: fragment-less mesh must not queue for MTLBinaryArchive"
        );
        assert_eq!(a.flush_now(), 0, "nothing queued to flush");
    }

    /// [`keep_runs`] for runs of one file each, with these lengths.
    fn keep_archives(files: &[u64], max_bytes: u64, max_files: usize) -> Vec<Option<Dropped>> {
        let runs: Vec<Run> = files.iter().map(|&bytes| Run { files: 1, bytes, big: bytes >= BIG_ARCHIVE_BYTES }).collect();
        keep_runs(&runs, max_bytes, max_files)
    }

    fn keep_archives_reserved(files: &[u64], max_bytes: u64, max_files: usize, reserve: u64) -> Vec<Option<Dropped>> {
        let runs: Vec<Run> = files.iter().map(|&bytes| Run { files: 1, bytes, big: bytes >= BIG_ARCHIVE_BYTES }).collect();
        keep_runs_reserved(&runs, max_bytes, max_files, reserve)
    }

    /// Count cap: 64 newest 1 MiB fragments must not evict an older 100 MiB warm shard (v412 deleted
    /// a 169 MiB archive for tiny prewarm flushes under "64 at most").
    #[test]
    fn substantial_small_archives_outlive_newer_fragments_under_count_cap() {
        const MIB: u64 = 1 << 20;
        // Newest first: 64 tiny fragments, then one 100 MiB warm shard (still "small" vs 128 MiB big).
        let mut files = vec![MIB; 64];
        files.push(100 * MIB);
        let kept = keep_archives(&files, 2048 * MIB, 64);
        assert_eq!(kept[64], None, "100 MiB warm shard stays");
        assert_eq!(
            kept[..64].iter().filter(|k| k.is_none()).count(),
            63,
            "fragments fill remaining slots; one fragment goes"
        );
        assert_eq!(kept.iter().filter(|k| *k == &Some(Dropped::Count)).count(), 1);
        // All substantial: newest-first count cap unchanged.
        let kept = keep_archives(&[10 * MIB; 70], 2048 * MIB, 64);
        assert!(kept[..64].iter().all(Option::is_none));
        assert!(kept[64..].iter().all(|k| *k == Some(Dropped::Count)));
        // Fragments alone still newest-first.
        let kept = keep_archives(&[MIB; 70], 2048 * MIB, 64);
        assert!(kept[..64].iter().all(Option::is_none));
        assert!(kept[64..].iter().all(|k| *k == Some(Dropped::Count)));
    }

    /// A big warm written first, then 64 small run files after it: the warm stays while the total
    /// is under the byte cap; the count cap drops only small files, and the byte cap drops small
    /// files (oldest first) before a big one (#207). On dev before the fix the warm was the oldest
    /// file and went first under both caps.
    #[test]
    fn a_warm_archive_outlives_newer_small_run_files() {
        const MIB: u64 = 1 << 20;
        // Newest written first: 64 small run files, then the warm (oldest).
        let mut files = vec![2 * MIB; 64];
        files.push(800 * MIB);
        let kept = keep_archives(&files, 2048 * MIB, 64);
        assert_eq!(kept[64], None, "the warm stays under the count cap");
        assert!(kept[..64].iter().all(Option::is_none));
        // One more small file: the count cap drops the oldest small one, not the warm.
        files.insert(0, 2 * MIB);
        let kept = keep_archives(&files, 2048 * MIB, 64);
        assert_eq!(kept[65], None, "the warm stays");
        assert_eq!(kept[64], Some(Dropped::Count), "the oldest small file goes");
        assert_eq!(kept.iter().filter(|k| k.is_some()).count(), 1);
        // Bytes: 1.2 GiB of newer small files on top of the 800 MiB warm, under a 1.5 GiB cap. The
        // small ones that don't fit go (oldest first) and the warm stays.
        let mut files = vec![40 * MIB; 30];
        files.push(800 * MIB);
        let kept = keep_archives(&files, 1536 * MIB, 64);
        assert_eq!(kept[30], None, "the warm stays under the byte cap");
        let small_kept = kept[..30].iter().filter(|k| k.is_none()).count();
        assert_eq!(small_kept, 18, "18 x 40 MiB fit beside the warm in 1.5 GiB");
        assert!(kept[..18].iter().all(Option::is_none), "the newest small files are the ones kept");
        assert!(kept[18..30].iter().all(|k| *k == Some(Dropped::Bytes)));
        // World runs write ~30-80 MiB: 17 newer files of 78 MiB (1.29 GiB) beside an 800 MiB warm
        // under 2 GiB. They are small files, so the byte cap drops them (oldest first) before the
        // warm. With a 64 MiB threshold they counted as big and the warm went (review of #237).
        let mut files = vec![78 * MIB; 17];
        files.push(800 * MIB);
        let kept = keep_archives(&files, 2048 * MIB, 64);
        assert_eq!(kept[17], None, "the warm stays beside 17 world-run files");
        assert!(kept[..16].iter().all(Option::is_none), "16 x 78 MiB (1,248 MiB) fit beside it");
        assert_eq!(kept[16], Some(Dropped::Bytes), "the oldest world-run file goes");
        // Two warms over the cap: the older warm goes.
        let kept = keep_archives(&[900 * MIB, 900 * MIB, MIB], 1024 * MIB, 64);
        assert_eq!(kept, vec![None, Some(Dropped::Bytes), None]);
    }

    /// Newest gameplay archive (~80 MiB) must outlive a stale warm when offline warms alone fill
    /// [`MAX_ARCHIVE_BYTES`]. Without [`SMALL_RUN_RESERVE_BYTES`], seven 585 MiB warms take the
    /// whole 4096 MiB cap and the newest small run is deleted — the live 5.2 GB metal/ case that
    /// forced multi-second compute PSO recompiles. Revert the reserve to 0 to fail this.
    #[test]
    fn newest_gameplay_archive_outlives_stale_warm_when_warms_fill_byte_cap() {
        const MIB: u64 = 1 << 20;
        // Newest first: one substantial small gameplay run, then seven warms that fill 4096 MiB.
        let mut files = vec![80 * MIB];
        files.extend(std::iter::repeat_n(585 * MIB, 7));
        let kept = keep_archives(&files, 4096 * MIB, 128);
        assert_eq!(kept[0], None, "newest gameplay archive stays under the {} MiB reserve", SMALL_RUN_RESERVE_BYTES >> 20);
        assert_eq!(
            kept[1..].iter().filter(|k| k.is_none()).count(),
            6,
            "six warms fit beside the reserved gameplay run"
        );
        assert_eq!(kept.iter().filter(|k| **k == Some(Dropped::Bytes)).count(), 1);
        assert_eq!(kept[7], Some(Dropped::Bytes), "oldest warm is the stale one dropped");

        // Reserve 0 reproduces the bug: warms fill the cap, gameplay goes.
        let broken = keep_archives_reserved(&files, 4096 * MIB, 128, 0);
        assert_eq!(broken[0], Some(Dropped::Bytes), "without the reserve the newest gameplay run is evicted");
        assert!(broken[1..].iter().all(Option::is_none), "all seven warms fit alone in 4096 MiB");
    }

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

    /// A compile refused at its deadline that then ends without an error is kept (in the archive,
    /// for the next run); one that ends in an error is not.
    #[test]
    fn a_compile_that_succeeds_past_its_deadline_is_kept() {
        let slow = |r: Result<u8, String>| {
            move || {
                std::thread::sleep(Duration::from_millis(200));
                r
            }
        };
        let (tx, rx) = mpsc::channel();
        let keep = |tx: mpsc::Sender<&'static str>, what| -> Option<Kept> { Some(Box::new(move || tx.send(what).unwrap())) };
        let late = compile_within(Duration::from_millis(10), "test", "late ok", keep(tx.clone(), "ok"), slow(Ok(1)));
        assert!(late.is_err_and(|e| e.contains("took over")));
        let failed = compile_within(Duration::from_millis(10), "test", "late error", keep(tx.clone(), "error"), slow(Err("no such function".into())));
        assert!(failed.is_err());
        let in_time = compile_within(Duration::from_secs(5), "test", "in time", keep(tx, "in time"), || Ok::<u8, String>(3));
        assert_eq!(in_time, Ok(3));
        // Only the late success; the other two senders are gone once their threads end.
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok("ok"));
        assert!(rx.recv_timeout(Duration::from_millis(500)).is_err());
    }

    #[test]
    fn compile_clock_integrates_overlapping_and_in_flight_compiles() {
        let t0 = Instant::now();
        let mut clock = CompileClock::default();
        assert_eq!(clock.total(t0), Duration::ZERO);

        clock.enter(t0);
        clock.enter(t0 + Duration::from_secs(1));
        // Sampled while both compiles are still running: 1s * 1 + 2s * 2 = 5s.
        assert_eq!(clock.total(t0 + Duration::from_secs(3)), Duration::from_secs(5));

        clock.leave(t0 + Duration::from_secs(4));
        clock.leave(t0 + Duration::from_secs(6));
        // Total: (4 - 0) + (6 - 1) = 9s, and idle time afterwards adds nothing.
        assert_eq!(clock.total(t0 + Duration::from_secs(6)), Duration::from_secs(9));
        assert_eq!(clock.total(t0 + Duration::from_secs(10)), Duration::from_secs(9));
    }

    #[test]
    fn recognizes_reported_metal_compiler_failures() {
        assert!(is_compiler_crash("Compiler encountered an internal error"));
        assert!(is_compiler_crash("Compilation failed: Compiler encountered an internal error."));
        assert!(is_compiler_crash(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
        ));
        assert!(!is_compiler_crash("Fragment input mismatching vertex shader output type"));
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
        let library = dev.newLibraryWithSource_options_error(&NSString::from_str(source), None).expect("test shaders");
        let d = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: the functions are of the stages they are set as; the descriptor has attachment 0.
        unsafe {
            d.setMeshFunction(library.newFunctionWithName(&NSString::from_str("test_mesh")).as_deref());
            d.setFragmentFunction(library.newFunctionWithName(&NSString::from_str("test_fragment")).as_deref());
            d.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        d
    }

    /// A mesh pipeline is compiled once: a later run finds it in the archive's file.
    #[test]
    fn a_mesh_pipeline_is_kept_in_the_archive() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(first.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        // Written here, not left to the drop: the writing thread may hold the archive just then.
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(second.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }

    #[test]
    fn missing_converter_fails_an_archive_test_only_when_gpu_is_required() {
        // Run a real consumer in fresh processes so the switches and Metal state are isolated.
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing-converter.dylib");
        let binary = std::env::current_exe().unwrap();
        for (required, expected) in [("0", "skipped:"), ("1", "BAREMETAL_REQUIRE_GPU is set")] {
            let output = std::process::Command::new(&binary)
                .args([
                    "--exact",
                    "archive::tests::a_pipeline_kept_late_is_in_the_archive_for_the_next_run",
                    "--nocapture",
                ])
                .env("BAREMETAL_MSC_DYLIB", &missing)
                .env("BAREMETAL_REQUIRE_GPU", required)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.success(), required == "0", "{stderr}");
            assert!(stderr.contains(expected), "{stderr}");
        }
    }

    /// What `keep_late` gives a compile refused at its deadline puts the pipeline in the archive's
    /// file: a later run finds it without compiling.
    #[test]
    fn a_pipeline_kept_late_is_in_the_archive_for_the_next_run() {
        let Some(m) = crate::msc::test_resource(crate::metal::Metal::new()) else { return };
        let Some(msc) = crate::msc::test_resource(m.msc()) else { return };
        let (_, lib) = msc.convert(include_bytes!("../tests/affine.dxil"), None).unwrap();
        let descriptor = || {
            let l = crate::metal::load_library(&m.dev, &lib).unwrap();
            let f = l.newFunctionWithName(&l.functionNames().iter().next().unwrap()).unwrap();
            let d = MTLComputePipelineDescriptor::new();
            d.setComputeFunction(Some(&f));
            d
        };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&m.dev, dir.path()).unwrap();
        let kept = first.keep_late("compute", descriptor(), |a, d| a.addComputePipelineFunctionsWithDescriptor_error(d).is_ok());
        kept();
        first.save();
        drop(first);
        let second = Archive::open_in(&m.dev, dir.path()).unwrap();
        let d = descriptor();
        d.setBinaryArchives(Some(&second.changing.read().unwrap().list));
        m.dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(&d, MTLPipelineOption::FailOnBinaryArchiveMiss, None)
            .expect("the pipeline kept late is in the reopened archive");
    }

    fn compute_descriptor(dev: &Dev, name: &str) -> Retained<MTLComputePipelineDescriptor> {
        let source = format!("kernel void {name}(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = i * {}u; }}", name.len());
        let library = dev.newLibraryWithSource_options_error(&NSString::from_str(&source), None).expect("test shader");
        let d = MTLComputePipelineDescriptor::new();
        d.setComputeFunction(library.newFunctionWithName(&NSString::from_str(name)).as_deref());
        d
    }

    fn archived_compute(a: &Archive, dev: &Dev, name: &str) -> bool {
        let d = compute_descriptor(dev, name);
        d.setBinaryArchives(Some(&a.changing.read().unwrap().list));
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(&d, MTLPipelineOption::FailOnBinaryArchiveMiss, None).is_ok()
    }

    /// Writing the archive leaves none of Metal's `gpuarchiver-` folders behind, and the folder
    /// is not needed afterwards: a second write and a later run still find every pipeline. It
    /// checks the folders the writes made, not the count: other processes write there too.
    #[test]
    fn writing_the_archive_leaves_no_metal_folders() {
        let Some(dev) = test_device() else { return };
        if Scratch::dir().is_none() {
            return;
        }
        let deleted = || DELETED.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let before = deleted();
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        for name in ["scratch_one", "scratch_two_kernel"] {
            a.compute(&dev, &compute_descriptor(&dev, name), name).unwrap();
            a.save();
        }
        drop(a);
        let ours: Vec<_> = deleted().into_iter().filter(|p| !before.contains(p)).collect();
        assert!(ours.len() >= 2, "each write made a folder and deleted it: {ours:?}");
        assert!(ours.iter().all(|p| !p.exists()), "Metal's write folders are deleted");
        let b = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&b, &dev, "scratch_one"));
        assert!(archived_compute(&b, &dev, "scratch_two_kernel"));
    }

    /// Three runs' files, oldest A; B and A written in the same second (tied): within the cap,
    /// the newest are kept, B before A by name, and A is deleted. A cap on the number of files
    /// keeps the newest the same way.
    #[test]
    fn the_cap_keeps_the_newest_archives() {
        let Some(dev) = test_device() else { return };
        let make = |dir: &std::path::Path| {
            let mut files = Vec::new();
            for (secs, kernel) in [(1000, "run_a_kernel"), (2000, "run_b_kernel_x"), (3000, "run_c_kernel_xy")] {
                let a = Archive::open_in_limited(&dev, dir, u64::MAX, usize::MAX).unwrap();
                a.compute(&dev, &compute_descriptor(&dev, kernel), kernel).unwrap();
                a.save();
                let path = a.path.clone();
                drop(a);
                let name = path.file_name().unwrap().to_str().unwrap();
                let prefix = &name[..name.find('-').unwrap() + 9];
                let named = dir.join(format!("{prefix}-{secs}-1-0.metalarchive"));
                std::fs::rename(&path, &named).unwrap();
                // A and B tie; C is newer.
                let t = SystemTime::UNIX_EPOCH + Duration::from_secs(if secs == 3000 { 3000 } else { 2000 });
                std::fs::File::options().write(true).open(&named).unwrap().set_modified(t).unwrap();
                files.push(named);
            }
            files
        };
        let len = |p: &std::path::PathBuf| std::fs::metadata(p).unwrap().len();

        let tied = SystemTime::UNIX_EPOCH + Duration::from_secs(2000);
        let dir = tempfile::tempdir().unwrap();
        let [a, b, c] = <[_; 3]>::try_from(make(dir.path())).unwrap();
        assert_eq!(
            std::fs::metadata(&a).unwrap().modified().unwrap(),
            tied,
            "loading A in later runs leaves its write mtime unchanged",
        );
        let opened = Archive::open_in_limited(&dev, dir.path(), len(&c) + len(&b), usize::MAX).unwrap();
        assert!(!a.exists() && b.exists() && c.exists(), "A, the oldest, goes");
        assert!(archived_compute(&opened, &dev, "run_b_kernel_x") && archived_compute(&opened, &dev, "run_c_kernel_xy"));
        assert!(!archived_compute(&opened, &dev, "run_a_kernel"));
        drop(opened);

        let dir = tempfile::tempdir().unwrap();
        let [a, b, c] = <[_; 3]>::try_from(make(dir.path())).unwrap();
        drop(Archive::open_in_limited(&dev, dir.path(), u64::MAX, 2).unwrap());
        assert!(!a.exists() && b.exists() && c.exists(), "two files kept: B and C");

        // Equal write mtimes break by numeric `(secs, seq)` with the old shared archive oldest.
        let dir = tempfile::tempdir().unwrap();
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let prefix = format!("pipelines-{}", &gpu[..8]);
        let legacy = dir.path().join(format!("{prefix}.metalarchive"));
        let secs_999 = dir.path().join(format!("{prefix}-999-1-0.metalarchive"));
        let seq_9 = dir.path().join(format!("{prefix}-1000-1-9.metalarchive"));
        let seq_10 = dir.path().join(format!("{prefix}-1000-1-10.metalarchive"));
        for p in [&legacy, &secs_999, &seq_9, &seq_10] {
            std::fs::File::create(p).unwrap().set_modified(tied).unwrap();
        }
        let ordered: Vec<_> = archive_files(dir.path(), &prefix, tied).into_iter().map(|(p, _)| p).collect();
        assert_eq!(ordered, vec![seq_10, seq_9, secs_999, legacy]);
    }

    /// Two archives open at once (an offline warm beside a game run) keep each other's pipelines.
    #[test]
    fn archives_open_side_by_side_keep_each_others_pipelines() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let warm = Archive::open_in(&dev, dir.path()).unwrap();
        let run = Archive::open_in(&dev, dir.path()).unwrap();
        warm.compute(&dev, &compute_descriptor(&dev, "warm_kernel"), "w").unwrap();
        run.compute(&dev, &compute_descriptor(&dev, "run_kernel_x"), "r").unwrap();
        run.save();
        warm.save();
        run.save();
        drop((warm, run));
        let next = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&next, &dev, "warm_kernel"));
        assert!(archived_compute(&next, &dev, "run_kernel_x"));
    }

    /// A run that loads the archive keeps it: its own file starts empty and the earlier one is
    /// left for later runs to read.
    #[test]
    fn a_later_run_keeps_what_earlier_runs_put_in_the_archive() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        first.compute(&dev, &compute_descriptor(&dev, "first_run"), "a").unwrap();
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&second, &dev, "first_run"));
        second.compute(&dev, &compute_descriptor(&dev, "second_run_kernel"), "b").unwrap();
        second.save();
        drop(second);
        let third = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&third, &dev, "second_run_kernel"), "the second run's pipeline");
        assert!(archived_compute(&third, &dev, "first_run"), "the first run's pipeline");
    }

    #[test]
    fn an_archive_over_the_size_cap_starts_fresh() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in_capped(&dev, dir.path(), u64::MAX).unwrap();
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        first.save();
        let path = first.path.clone();
        drop(first);

        let size = std::fs::metadata(&path).unwrap().len();
        assert!(size > 1);

        // At the cap (`len <= max_bytes`), the cached pipeline stays.
        let kept = Archive::open_in_capped(&dev, dir.path(), size).unwrap();
        assert!(kept.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
        drop(kept);

        // Past the cap (`len > max_bytes`), `open_in` removes the file and opens an empty archive
        // that still compiles, stores and saves new pipelines cleanly.
        let reset = Archive::open_in_capped(&dev, dir.path(), size - 1).unwrap();
        assert!(!path.exists());
        assert!(reset.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        reset.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        reset.save();
        drop(reset);

        let reopened = Archive::open_in_capped(&dev, dir.path(), u64::MAX).unwrap();
        assert!(reopened.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }

    /// A compile is not held up by a write: the write used to hold `changing` for reading for its
    /// whole length (4.6 s in a run before #178), and the compile's add, taking it for writing,
    /// waited for it, and every lookup after the add waited behind it.
    #[test]
    fn a_compile_does_not_wait_for_a_write() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            // What the old write held while it serialised.
            let writing = a.changing.read().unwrap();
            s.spawn(|| tx.send(a.compute(&dev, &compute_descriptor(&dev, "during_write"), "w").is_ok()).unwrap());
            let made = rx.recv_timeout(Duration::from_secs(30));
            drop(writing);
            assert_eq!(made, Ok(true), "the compile waited for the write");
        });
        a.save();
        drop(a);
        let next = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&next, &dev, "during_write"), "queued, then added at the write");
    }

    /// A lookup is not held up by an add (a cold one can take as long as a compile): it searches
    /// all but the archive being added to meanwhile.
    #[test]
    fn a_lookup_does_not_wait_for_an_add() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        first.compute(&dev, &compute_descriptor(&dev, "loaded_kernel"), "l").unwrap();
        first.save();
        drop(first);
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            // What the writer holds while it adds.
            let adding = a.changing.write().unwrap();
            s.spawn(|| tx.send(a.compute(&dev, &compute_descriptor(&dev, "loaded_kernel"), "l").is_ok()).unwrap());
            let found = rx.recv_timeout(Duration::from_secs(30));
            drop(adding);
            assert_eq!(found, Ok(true), "the lookup waited for the add");
        });
        // Found in the loaded file, not compiled: nothing to write.
        a.save();
        assert!(!a.path.exists());
    }

    /// While the writer adds, a lookup still finds what this run has already written, beside the
    /// files loaded: only the archive being added to is left out of `settled` (#108). Same-run
    /// session reuse covers that hole so the not-yet-written key is not compiled again.
    #[test]
    fn a_lookup_during_an_add_finds_what_this_run_wrote() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        first.compute(&dev, &compute_descriptor(&dev, "from_an_earlier_run"), "e").unwrap();
        first.save();
        drop(first);
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        assert_eq!(a.loaded.count(), 1);
        a.compute(&dev, &compute_descriptor(&dev, "written_by_this_run"), "written_by_this_run").unwrap();
        assert_eq!(a.save_within(Duration::ZERO), 0, "added and written");
        a.compute(&dev, &compute_descriptor(&dev, "added_not_written"), "added_not_written").unwrap();
        assert_eq!(a.round(Duration::MAX, WRITE_EVERY), 0, "added, not written yet");
        assert_eq!(a.looked_counts(), [0, 2, 0, 0], "both new to this run");
        let session0 = archive_session_hits();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            // What the writer holds while it adds, for as long as a slow add takes.
            let adding = a.changing.write().unwrap();
            s.spawn(|| {
                for name in ["written_by_this_run", "from_an_earlier_run", "added_not_written"] {
                    tx.send(a.compute(&dev, &compute_descriptor(&dev, name), name).is_ok()).unwrap();
                }
            });
            let made: Vec<_> = (0..3).map(|_| rx.recv_timeout(Duration::from_secs(30))).collect();
            drop(adding);
            assert_eq!(made, [Ok(true); 3], "a lookup waited for the add");
        });
        // Written files found via settled; same-run keys reuse the session (no second compile).
        assert_eq!(a.looked_counts(), [1, 2, 1, 0], "earlier-run hit aside; session covers this run's keys");
        assert!(archive_session_hits() >= session0 + 2, "session prevented recompile of this run's keys");
    }

    /// A pipeline written to the archive is found on the next lookup without a second compile.
    /// Revert session insert-on-compile / archive put to fail the pending reuse; clear_session
    /// then proves the on-disk hit path.
    #[test]
    fn archive_written_pipeline_found_on_next_lookup_no_recompile() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        a.compute(&dev, &compute_descriptor(&dev, "once_only"), "once_only").unwrap();
        let misses = a.looked[1].load(Ordering::Relaxed);
        let session0 = archive_session_hits();
        // Still pending / in adding: must not miss and compile again.
        a.compute(&dev, &compute_descriptor(&dev, "once_only"), "once_only").unwrap();
        assert!(archive_session_hits() > session0, "session reuse before the writer flushes");
        assert_eq!(a.looked[1].load(Ordering::Relaxed), misses, "no second archive miss");
        a.save();
        a.clear_session();
        let hits = a.looked[0].load(Ordering::Relaxed);
        a.compute(&dev, &compute_descriptor(&dev, "once_only"), "once_only").unwrap();
        assert!(a.looked[0].load(Ordering::Relaxed) > hits, "written archive hit after session cleared");
        assert_eq!(a.looked[1].load(Ordering::Relaxed), misses, "still no new miss");
    }

    /// Beginning another archive mid-session (`write` replaces `adding`) must leave prior pipelines
    /// searchable in settled / own.list. Revert the settled update in `write` to fail.
    #[test]
    fn archive_replace_mid_session_keeps_needed_pipelines() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = most(&dev, dir.path(), 2);
        a.compute(&dev, &compute_descriptor(&dev, "keep_after_replace"), "keep_after_replace").unwrap();
        a.compute(&dev, &compute_descriptor(&dev, "fill_batch"), "fill_batch").unwrap();
        assert_eq!(a.round(Duration::MAX, WRITE_EVERY), 0, "full batch written, new adding begun");
        assert!(std::fs::read_dir(dir.path()).unwrap().count() >= 1, "at least one archive file");
        a.clear_session();
        assert!(archived_compute(&a, &dev, "keep_after_replace"), "still in settled after replace");
        assert!(archived_compute(&a, &dev, "fill_batch"), "batch-mate still in settled after replace");
        let misses = a.looked[1].load(Ordering::Relaxed);
        let hits = a.looked[0].load(Ordering::Relaxed);
        a.compute(&dev, &compute_descriptor(&dev, "keep_after_replace"), "keep_after_replace").unwrap();
        assert!(a.looked[0].load(Ordering::Relaxed) > hits, "public lookup hits after replace");
        assert_eq!(a.looked[1].load(Ordering::Relaxed), misses, "replace must not force a recompile");
    }

    /// A write adds queued pipelines for about its budget only; the rest stay queued, in order,
    /// ahead of what is queued after.
    #[test]
    fn a_write_adds_for_its_budget_and_keeps_the_rest_queued() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        let (tx, rx) = mpsc::channel();
        // Add 2 alone outlasts the budget and the others take no time, so a slow machine
        // can't stop the round early (#665).
        let slow = |n: u8| -> (&'static str, Add) {
            let tx = tx.clone();
            (
                "test add",
                Box::new(move |_| {
                    if n == 2 {
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    tx.send(n).unwrap();
                    false
                }),
            )
        };
        a.pending.lock().unwrap().extend([slow(1), slow(2), slow(3)]);
        assert_eq!(a.save_within(Duration::from_millis(100)), 1, "one left: the writer goes again at once (#217)");
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [1, 2]);
        a.pending.lock().unwrap().push(slow(4));
        assert_eq!(a.save_within(Duration::MAX), 0);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [3, 4]);
        // Nothing Metal took, nothing written.
        assert!(!a.path.exists());
        // At exit, what an open archive still has queued is added (#217).
        a.pending.lock().unwrap().push(slow(5));
        assert_eq!(save_pipeline_archives(Duration::MAX), 0);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [5]);
    }

    /// With no files loaded (a first run, a wiped cache) and the writer adding to the run's own
    /// archive, a lookup has nothing to search: it is a miss without asking Metal, which Apple
    /// doesn't say how it treats an empty list under `FailOnBinaryArchiveMiss` (#217).
    #[test]
    fn a_lookup_with_nothing_to_search_is_a_miss_without_metal() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        assert_eq!(a.loaded.count(), 0);
        let asked = std::cell::Cell::new(false);
        // Held on this thread while `lookup` runs on it too: that works only because `lookup`
        // takes `changing` with `try_read`; with `read` this test would deadlock.
        let (_, misses0) = archive_counts();
        let adding = a.changing.write().unwrap();
        let got = a.lookup(|_| asked.set(true), || Some(()));
        drop(adding);
        assert!(got.is_none() && !asked.get(), "a miss, and Metal not asked");
        let (hits1, misses1) = archive_counts();
        assert!(misses1 > misses0, "miss counted");
        // Not being added to: the run's own archive is searched as before.
        assert_eq!(a.lookup(|l| asked.set(l.count() == 1), || Some(())), Some(()));
        assert!(asked.get());
        assert!(archive_counts().0 > hits1, "hit counted");
    }

    #[test]
    fn compute_archive_hits_after_flush_across_reloaded_libraries() {
        let Some(m) = crate::msc::test_resource(crate::metal::Metal::new()) else { return };
        let Some(msc) = crate::msc::test_resource(m.msc()) else { return };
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
        // What the `pipeline-archive` thread does every `SAVE_EVERY`, with no drop (`Title` is in a static).
        a1.save();
        assert!(a1.pending.lock().unwrap().is_empty());
        assert!(a1.path.exists());

        // Load the converted metallib again from memory (as a second run does)
        // and verify FailOnBinaryArchiveMiss hits on the reopened archive.
        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        d2.setBinaryArchives(Some(&a2.changing.read().unwrap().list));
        m.dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &d2,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("reopened archive should hit FailOnBinaryArchiveMiss");
    }

    /// Archived compute hits; never-archived still compiles. Revert early_write / miss→queue to fail.
    #[test]
    fn archived_compute_is_taken_from_archive_unarchived_still_compiles() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        let kept = compute_descriptor(&dev, "freeze_why_kept");
        a.compute(&dev, &kept, "freeze_why_kept").unwrap();
        assert!(a.early_write.load(Ordering::Relaxed), "cold miss requests an early archive write");
        a.save();
        assert!(archived_compute(&a, &dev, "freeze_why_kept"), "archived compute must hit");

        let later = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&later, &dev, "freeze_why_kept"), "reopened archive still hits");
        assert!(!archived_compute(&later, &dev, "freeze_why_never"), "never-archived still misses");
        let miss = compute_descriptor(&dev, "freeze_why_never");
        later.early_write.store(false, Ordering::Relaxed);
        later.compute(&dev, &miss, "freeze_why_never").unwrap();
        assert!(later.early_write.load(Ordering::Relaxed), "unarchived compile still queues + early-write");
        later.save();
        assert!(archived_compute(&later, &dev, "freeze_why_never"), "fallback compile then archives");
    }

    /// Converted libraries, as a title's (every function is `main`): 8 compute pipelines and 8
    /// render pipelines, one of each saved at a time. A later run finds them all, but not one
    /// never added. Metal loses pipelines of an archive that is added to once it was written: of
    /// these it kept one of each, and half of the writes failed.
    #[test]
    fn converted_pipelines_saved_one_at_a_time_are_all_kept() {
        let Some(m) = crate::msc::test_resource(crate::metal::Metal::new()) else { return };
        let Some(msc) = crate::msc::test_resource(m.msc()) else { return };
        let lib = |dxil: &[u8]| msc.convert(dxil, None).unwrap().1;
        let function = |lib: &[u8]| {
            let l = crate::metal::load_library(&m.dev, lib).unwrap();
            let name = l.functionNames().iter().next().unwrap();
            l.newFunctionWithName(&name).unwrap()
        };
        let compute = [
            lib(include_bytes!("../tests/affine.dxil")),
            lib(include_bytes!("../tests/fixtures/heap_rw.dxil")),
            lib(include_bytes!("../tests/fixtures/tex_fill.dxil")),
            lib(include_bytes!("../tests/fixtures/uint_fill.dxil")),
            lib(include_bytes!("../tests/fixtures/sample2d.dxil")),
            lib(include_bytes!("../tests/fixtures/sample3d.dxil")),
            lib(include_bytes!("../tests/fixtures/sample2darray.dxil")),
            lib(include_bytes!("../tests/fixtures/sample2d_grad.dxil")),
        ];
        let vertex = lib(include_bytes!("../tests/fixtures/tri_vs.dxil"));
        let pixel = [lib(include_bytes!("../tests/fixtures/tri_ps.dxil")), lib(include_bytes!("../tests/fixtures/heap_ps.dxil"))];
        let formats = [
            MTLPixelFormat::RGBA8Unorm,
            MTLPixelFormat::RGBA16Float,
            MTLPixelFormat::RGBA32Float,
            MTLPixelFormat::BGRA8Unorm,
            MTLPixelFormat::RG16Float, // never added
        ];
        let compute_n = |n: usize| {
            let d = MTLComputePipelineDescriptor::new();
            d.setComputeFunction(Some(&function(&compute[n])));
            d
        };
        let render_n = |n: usize| {
            let d = MTLRenderPipelineDescriptor::new();
            let v = function(&vertex);
            let layout = MTLVertexDescriptor::new();
            for a in v.vertexAttributes().unwrap().iter() {
                // SAFETY: the attribute's own index; buffer 6 has a layout (below).
                unsafe {
                    let at = layout.attributes().objectAtIndexedSubscript(a.attributeIndex());
                    at.setFormat(MTLVertexFormat::Float4);
                    at.setBufferIndex(6);
                    at.setOffset(0);
                    layout.layouts().objectAtIndexedSubscript(6).setStride(16);
                }
            }
            d.setVertexDescriptor(Some(&layout));
            d.setVertexFunction(Some(&v));
            d.setFragmentFunction(Some(&function(&pixel[n % 2])));
            // SAFETY: the descriptor has attachment 0.
            unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(formats[n / 2]);
            d
        };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&m.dev, dir.path()).unwrap();
        for n in 0..8 {
            // Unique crash keys: converted entry points are often all `main`, and session
            // reuse must not collapse distinct DXIL / formats onto the first PSO.
            a.compute(&m.dev, &compute_n(n), &format!("compute-{n}")).unwrap();
            a.render(&m.dev, &render_n(n), &format!("render-{n}")).unwrap();
            a.save();
        }
        drop(a);
        let later = Archive::open_in(&m.dev, dir.path()).unwrap();
        let only = MTLPipelineOption::FailOnBinaryArchiveMiss;
        let compute_kept = |n: usize| {
            let d = compute_n(n);
            d.setBinaryArchives(Some(&later.loaded));
            m.dev.newComputePipelineStateWithDescriptor_options_reflection_error(&d, only, None).is_ok()
        };
        let render_kept = |n: usize| {
            let d = render_n(n);
            d.setBinaryArchives(Some(&later.loaded));
            m.dev.newRenderPipelineStateWithDescriptor_options_reflection_error(&d, only, None).is_ok()
        };
        let kept = ((0..8).filter(|&n| compute_kept(n)).count(), (0..8).filter(|&n| render_kept(n)).count());
        assert_eq!(kept, (8, 8), "compute and render pipelines kept");
        assert!(!render_kept(8), "one never added was found");
    }

    /// The writer's rounds add pipelines and leave them for the next write, [`WRITE_EVERY`] after
    /// the first; an exit writes them though nothing is queued by then, and then has nothing to
    /// write. Each write is a file of its own, an earlier one is not written again, and a later
    /// run finds every pipeline.
    #[test]
    fn pipelines_added_are_written_later_or_at_the_exit_each_in_one_file() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let files = || {
            let mut f: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().map(|e| (e.path(), std::fs::read(e.path()).unwrap())).collect();
            f.sort();
            f
        };
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        a.compute(&dev, &compute_descriptor(&dev, "first_write"), "a").unwrap();
        assert_eq!(a.round(Duration::MAX, WRITE_EVERY), 0);
        assert!(files().is_empty(), "written before its time");
        assert!(archived_compute(&a, &dev, "first_write"), "found in this run before it is written");
        assert_eq!(a.save_within(Duration::ZERO), 0);
        let first = files();
        assert_eq!(first.len(), 1, "added, with nothing queued, and written at the exit");
        assert_eq!(a.save_within(Duration::ZERO), 0);
        assert_eq!(files(), first, "nothing new to write");
        a.compute(&dev, &compute_descriptor(&dev, "the_second_write"), "b").unwrap();
        a.save();
        let second = files();
        assert_eq!(second.len(), 2, "a file for each write");
        assert!(second.contains(&first[0]), "the first file was written again");
        assert!(archived_compute(&a, &dev, "first_write") && archived_compute(&a, &dev, "the_second_write"), "both found in this run");
        drop(a);
        let later = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&later, &dev, "first_write") && archived_compute(&later, &dev, "the_second_write"));
        assert!(!archived_compute(&later, &dev, "never_added_to_any"));
    }

    /// The caps take the files of one run together: it goes as a whole, and counts with all of its
    /// files. Names without a write's number (older builds' and a run's first) and the old shared
    /// one are runs too.
    #[test]
    fn the_files_of_one_run_are_kept_or_dropped_together() {
        const MIB: u64 = 1 << 20;
        let p = "pipelines-0123abcd";
        let file = |name: &str, mib: u64| (std::path::PathBuf::from(format!("/x/{p}{name}.metalarchive")), mib * MIB);
        for (name, run) in [("-100-7-0", "-100-7-0"), ("-100-7-0-1", "-100-7-0"), ("-100-7-0-12", "-100-7-0"), ("-100-7-1-1", "-100-7-1"), ("-100-70-1", "-100-70-1"), ("", "")] {
            assert_eq!(run_of(&format!("{p}{name}.metalarchive"), p), format!("{p}{run}"), "{name}");
        }
        // Newest first: two runs of three and two files, then one small run of four files of 20 MiB.
        let mut files = vec![file("-300-9-0-2", 2), file("-200-8-0-1", 2), file("-300-9-0-1", 2), file("-300-9-0", 2), file("-200-8-0", 2)];
        files.extend((0..4).map(|n| file(&if n == 0 { "-100-7-0".into() } else { format!("-100-7-0-{n}") }, 20)));
        let (none, count, bytes) = (None, Some(Dropped::Count), Some(Dropped::Bytes));
        assert_eq!(keep_files(&files, p, 2048 * MIB, 9), vec![none; 9], "nine files in all");
        assert_eq!(keep_files(&files, p, 2048 * MIB, 8), [vec![none; 5], vec![count; 4]].concat(), "the oldest run goes whole");
        // Four files: the newest run, and neither of the others, though one of their files is newer
        // than two of its.
        assert_eq!(keep_files(&files, p, 2048 * MIB, 4), [vec![none, count, none, none, count], vec![count; 4]].concat());
        // Bytes for the two newest runs only: none of the third's files stays.
        assert_eq!(keep_files(&files, p, 86 * MIB, 64), [vec![none; 5], vec![bytes; 4]].concat());
    }

    /// Small multi-part runs below [`BIG_ARCHIVE_BYTES`] do not push out a warm under the byte cap.
    #[test]
    fn cold_runs_in_parts_do_not_push_out_a_warm() {
        const MIB: u64 = 1 << 20;
        let p = "pipelines-0123abcd";
        let file = |run: u32, part: u32, mib: u64| (std::path::PathBuf::from(format!("/x/{p}-{run}-7-0-{part}.metalarchive")), mib * MIB);
        let mut files: Vec<_> = [400, 300, 200].into_iter().flat_map(|run| (1..10).map(move |part| (run, part))).map(|(run, part)| file(run, part, 12)).collect();
        files.push(file(100, 0, 800));
        let kept = keep_files(&files, p, 1050 * MIB, 64);
        assert_eq!(kept[27], None, "the warm stays");
        assert!(kept[..18].iter().all(Option::is_none), "two small runs (216 MiB) fit beside it");
        assert!(kept[18..27].iter().all(|k| *k == Some(Dropped::Bytes)), "the oldest goes whole");
    }

    /// A multi-shard warm run whose shards each sit below [`BIG_ARCHIVE_BYTES`] (e.g. 50–80 MiB)
    /// but whose total reaches [`BIG_ARCHIVE_BYTES`] is protected as big under the count cap.
    #[test]
    fn multi_shard_warm_run_outlives_smaller_runs_under_count_cap() {
        const MIB: u64 = 1 << 20;
        let p = "pipelines-0123abcd";
        let file = |run: u32, part: u32, mib: u64| (std::path::PathBuf::from(format!("/x/{p}-{run}-7-0-{part}.metalarchive")), mib * MIB);
        // Newest first: 65 single-file small runs (10 MiB each), then an older 10-shard warm run
        // of 60 MiB shards (600 MiB total, every shard < 128 MiB).
        let mut files: Vec<_> = (0..65).rev().map(|i| file(1000 + i, 0, 10)).collect();
        files.extend((0..10).map(|part| file(100, part, 60)));
        let kept = keep_files(&files, p, 2048 * MIB, 64);
        assert!(kept[65..].iter().all(Option::is_none), "all 10 warm shards stay protected");
        assert!(kept[..64].iter().all(Option::is_none), "64 newest small runs fit");
        assert_eq!(kept[64], Some(Dropped::Count), "oldest small run is evicted, not the warm");

        // Exact BIG_ARCHIVE_BYTES boundary (2 x 64 MiB = 128 MiB) also counts as big.
        let mut boundary: Vec<_> = (0..5).rev().map(|i| file(500 + i, 0, 10)).collect();
        boundary.extend([file(50, 0, 64), file(50, 1, 64)]);
        let kept = keep_files(&boundary, p, 2048 * MIB, 4);
        assert!(kept[5..].iter().all(Option::is_none), "128 MiB multi-shard warm stays");
        assert_eq!(kept[4], Some(Dropped::Count), "oldest small run goes under count cap 4");
    }

    /// Review of #275: the count cap bounds the files a run opens and searches, not the runs. Whole
    /// runs go, oldest first; the newest stays whatever its number.
    #[test]
    fn the_count_cap_counts_files() {
        let p = "pipelines-0123abcd";
        let runs = |counts: &[usize]| -> Vec<_> {
            counts.iter().zip((1..=counts.len()).rev()).flat_map(|(&n, run)| (0..n).map(move |part| (std::path::PathBuf::from(format!("/x/{p}-{run}-7-0-{part}.metalarchive")), 1 << 20))).collect()
        };
        let kept = |counts: &[usize]| keep_files(&runs(counts), p, u64::MAX, 64).iter().filter(|k| k.is_none()).count();
        assert_eq!(kept(&[30, 30, 10, 2]), 60, "a run that passes the cap goes whole, and so do older ones");
        assert_eq!(kept(&[1; 100]), 64, "runs of one file, as before");
        assert_eq!(kept(&[70, 1]), 70, "the newest run is kept");
    }

    /// Review of #275: a run that misses a little all the time makes fewer files as it goes on.
    #[test]
    fn a_long_run_writes_less_often() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        let round = |timed: u32, waited: u64| {
            a.compute(&dev, &compute_descriptor(&dev, &format!("trickle_{timed}_{waited}")), "a").unwrap();
            assert_eq!(a.round(Duration::MAX, Duration::from_secs(3600)), 0);
            let mut own = a.changing.write().unwrap();
            (own.timed, own.since) = (timed, Instant::now().checked_sub(Duration::from_secs(waited)));
            drop(own);
            let before = std::fs::read_dir(dir.path()).unwrap().count();
            assert_eq!(a.round(Duration::MAX, Duration::from_secs(1)), 0);
            std::fs::read_dir(dir.path()).unwrap().count() > before
        };
        assert!(round(0, 1), "the usual wait");
        assert!(!round(DOUBLE_AFTER, 1), "twice as long after {DOUBLE_AFTER} timed writes");
        assert!(round(DOUBLE_AFTER, 2));
        assert_eq!(a.changing.read().unwrap().timed, DOUBLE_AFTER + 1, "each timed write counts");
        assert!(round(u32::MAX - 1, 32), "and no longer than 32 times");
    }

    /// Review of #275: a split stops after its time in a round and goes on in the next, so an exit
    /// does not wait for all of it; and at an exit no part is begun past the exit's time.
    #[test]
    fn a_split_goes_on_in_the_next_round_and_an_exit_begins_no_part_late() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let wait = Duration::from_nanos(1);
        let a = most(&dev, dir.path(), 8);
        let all = names("split_later", 4);
        queue_all(&a, &dev, &all);
        let (tx, tries) = mpsc::channel();
        let slow = tx.clone();
        *a.fault.lock().unwrap() = Some(Box::new(move |_, n| {
            std::thread::sleep(if n == 4 { SPLIT_FOR } else { Duration::ZERO });
            slow.send(n).unwrap();
            n > 1
        }));
        assert_eq!(a.round(Duration::MAX, wait), 4, "both halves are left");
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4]);
        assert_eq!(a.round(Duration::MAX, wait), 0);
        assert_eq!(tries.try_iter().count(), 6, "two halves, each split in two");
        drop(a);
        assert_eq!(kept_of(&dev, dir.path(), &all), (4, 4));

        let other = tempfile::tempdir().unwrap();
        let b = most(&dev, other.path(), 8);
        queue_all(&b, &dev, &names("exit_split", 4));
        assert_eq!(b.round(Duration::MAX, WRITE_EVERY), 0);
        *b.fault.lock().unwrap() = Some(Box::new(move |_, n| {
            tx.send(n).unwrap();
            std::thread::sleep(if n == 2 { Duration::from_millis(600) } else { Duration::ZERO });
            n == 4
        }));
        assert_eq!(b.save_within(Duration::from_millis(500)), 0);
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4, 2], "the second half is not begun");
        *b.fault.lock().unwrap() = None;
    }

    /// Adding a split's pipelines again can be slow (Metal may compile them again: about half a
    /// second each for 1,942 kept ones), so a part keeps its time while it is added too. It goes on
    /// in the next round, in the same archive, so that slow adds do not make small files; an exit
    /// writes what was added by then.
    #[test]
    fn a_part_added_slowly_keeps_its_time_and_goes_on_in_its_archive() {
        let Some(dev) = test_device() else { return };
        let slow = |a: &Arc<Archive>, what: &str, again: Duration| {
            let all = names(what, 4);
            for name in &all {
                let (d, adds) = (Sendable(compute_descriptor(&dev, name)), AtomicU32::new(0));
                let add: Add = Box::new(move |archive| {
                    let d = &d;
                    if adds.fetch_add(1, Ordering::Relaxed) > 0 {
                        std::thread::sleep(again);
                    }
                    archive.addComputePipelineFunctionsWithDescriptor_error(&d.0).is_ok()
                });
                a.pending.lock().unwrap().push(("slow", add));
            }
            all
        };
        let tried = |a: &Arc<Archive>| {
            let (tx, tries) = mpsc::channel();
            *a.fault.lock().unwrap() = Some(Box::new(move |_, n| tx.send(n).is_ok() && n == 4));
            tries
        };
        let dir = tempfile::tempdir().unwrap();
        let wait = Duration::from_nanos(1);
        let a = most(&dev, dir.path(), 8);
        let all = slow(&a, "slow_part", SPLIT_FOR);
        let tries = tried(&a);
        assert_eq!(a.round(Duration::MAX, wait), 4, "one is added again, and its time is over");
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4], "a part not whole is not written");
        assert_eq!(a.round(Duration::MAX, wait), 2, "the part is written once whole");
        assert_eq!(a.round(Duration::MAX, wait), 2);
        assert_eq!(a.round(Duration::MAX, wait), 0);
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [2, 2]);
        drop(a);
        assert_eq!(kept_of(&dev, dir.path(), &all), (4, 2));

        // At an exit: one is added again past its time, and written; the other three are lost.
        let dir = tempfile::tempdir().unwrap();
        let b = most(&dev, dir.path(), 8);
        let all = slow(&b, "slow_exit", Duration::from_millis(600));
        let tries = tried(&b);
        assert_eq!(b.save_within(Duration::from_millis(500)), 0);
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4, 1]);
        drop(b);
        assert_eq!(kept_of(&dev, dir.path(), &all), (1, 1));

        // A part begun in a round and not whole is written at an exit too.
        let dir = tempfile::tempdir().unwrap();
        let c = most(&dev, dir.path(), 8);
        let all = slow(&c, "slow_both", SPLIT_FOR);
        let tries = tried(&c);
        assert_eq!(c.round(Duration::MAX, wait), 4);
        assert_eq!(c.save_within(Duration::from_millis(1)), 0);
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4, 2]);
        drop(c);
        assert_eq!(kept_of(&dev, dir.path(), &all), (2, 1));
    }

    /// Each lookup counts once, as found or not: one with no file and nothing added to search too.
    #[test]
    fn lookups_are_counted_once_as_found_or_not() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let looked = |a: &Archive| [0, 1].map(|k| a.looked[k].load(Ordering::Relaxed));
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        a.compute(&dev, &compute_descriptor(&dev, "counted"), "a").unwrap();
        assert_eq!(looked(&a), [0, 1], "not in an empty archive");
        {
            // As while the writer adds, with no file loaded: nothing to search.
            let _adding = a.changing.write().unwrap();
            assert!(a.lookup(|_| (), || Some(())).is_none());
        }
        assert_eq!(looked(&a), [0, 2]);
        a.save();
        drop(a);
        let later = Archive::open_in(&dev, dir.path()).unwrap();
        later.compute(&dev, &compute_descriptor(&dev, "counted"), "a").unwrap();
        later.compute(&dev, &compute_descriptor(&dev, "not_counted_before"), "b").unwrap();
        assert_eq!(looked(&later), [1, 1]);
    }

    /// How many of `names` a later run finds, and the files it has to look in.
    fn kept_of(dev: &Dev, dir: &std::path::Path, names: &[String]) -> (usize, usize) {
        let later = Archive::open_in(dev, dir).unwrap();
        (names.iter().filter(|n| archived_compute(&later, dev, n)).count(), std::fs::read_dir(dir).unwrap().count())
    }

    fn most(dev: &Dev, dir: &std::path::Path, most: usize) -> Arc<Archive> {
        Archive::open_in_most(dev, dir, MAX_ARCHIVE_BYTES, MAX_ARCHIVE_FILES, most).unwrap()
    }

    fn queue_all(a: &Arc<Archive>, dev: &Dev, names: &[String]) {
        for n in names {
            a.compute(dev, &compute_descriptor(dev, n), n).unwrap();
        }
    }

    fn names(what: &str, n: usize) -> Vec<String> {
        (0..n).map(|k| format!("{what}_{k}")).collect()
    }

    /// Metal's compiler service can crash on a big write, so a full archive is written
    /// at once, in a round that would not write yet, and the rest wait for their time.
    #[test]
    fn a_full_archive_is_written_at_once_and_another_begun() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = most(&dev, dir.path(), 3);
        let names = names("full_batch", 7);
        queue_all(&a, &dev, &names);
        assert_eq!(a.round(Duration::MAX, WRITE_EVERY), 0);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2, "two full archives, and one pipeline that waits");
        assert!(names.iter().all(|n| archived_compute(&a, &dev, n)), "all are found in this run");
        a.save();
        drop(a);
        assert_eq!(kept_of(&dev, dir.path(), &names), (7, 3));
    }

    /// A write that crashes the service is split until each part is written: nothing is lost.
    #[test]
    fn a_write_that_crashes_the_service_is_split_and_all_are_kept() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = most(&dev, dir.path(), 8);
        *a.fault.lock().unwrap() = Some(Box::new(|_, n| n > 2));
        let names = names("too_big", 7);
        queue_all(&a, &dev, &names);
        a.save();
        drop(a);
        assert_eq!(kept_of(&dev, dir.path(), &names), (7, 4), "1 + 2 and 2 + 2");
    }

    /// One pipeline that crashes the service in any archive costs only itself, and later writes go
    /// on. Another kind of failure is not split.
    #[test]
    fn only_a_pipeline_that_crashes_the_service_alone_is_lost() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = most(&dev, dir.path(), 8);
        let d = dev.clone();
        *a.fault.lock().unwrap() = Some(Box::new(move |archive, _| {
            let bad = compute_descriptor(&d, "bad_one_3");
            bad.setBinaryArchives(Some(&NSArray::from_slice(&[archive])));
            d.newComputePipelineStateWithDescriptor_options_reflection_error(&bad, MTLPipelineOption::FailOnBinaryArchiveMiss, None).is_ok()
        }));
        let (mut all, later) = (names("bad_one", 6), names("after_bad", 2));
        queue_all(&a, &dev, &all);
        a.save();
        queue_all(&a, &dev, &later);
        a.save();
        drop(a);
        let bad = all.remove(3);
        all.extend(later);
        assert_eq!(kept_of(&dev, dir.path(), &all).0, 7, "every other pipeline");
        assert_eq!(kept_of(&dev, dir.path(), &[bad]).0, 0);
    }

    /// At an exit a failed write is not split past its time, and the writes of full archives count
    /// in the time the adds have (the exit waits 8 s in all).
    #[test]
    fn an_exit_keeps_its_time_through_several_writes_and_failed_ones() {
        let Some(dev) = test_device() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = most(&dev, dir.path(), 8);
        queue_all(&a, &dev, &names("exit_fails", 4));
        assert_eq!(a.round(Duration::MAX, WRITE_EVERY), 0);
        let (tx, tries) = mpsc::channel();
        *a.fault.lock().unwrap() = Some(Box::new(move |_, n| tx.send(n).is_ok()));
        assert_eq!(a.save_within(Duration::ZERO), 0);
        assert_eq!(tries.try_iter().collect::<Vec<_>>(), [4], "tried once, not split");

        let b = most(&dev, dir.path(), 1);
        queue_all(&b, &dev, &names("exit_slow", 4));
        *b.fault.lock().unwrap() = Some(Box::new(|_, _| {
            std::thread::sleep(Duration::from_millis(300));
            false
        }));
        assert_eq!(b.save_within(Duration::from_millis(250)), 3, "the first write took the time the other adds had");
        *b.fault.lock().unwrap() = None;
    }
}
