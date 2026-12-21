//! What the shader prewarm pool (`pipeline::prewarm`) works on first: the containers earlier runs
//! bound (the list of first binds, `shader_cache::first_binds_file`), then the rest in the order
//! the title registers them. A cold first world frame binds about 1,300 shaders; registered in
//! order, they wait behind most of the title's ~21,600.
//!
//! And the containers a run translates, kept as the title passed them ([`keep`]), so that
//! `baremetal translate --cache` can translate them again after the translator changed, with no
//! title running. On the native host the title hands the device pieces (code, metadata) and the
//! container is put together here, so the containers in the game's files are other bytes with
//! other cache keys: the warm-up has to go from what a run saw.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Entries the list keeps: far more than a world frame binds.
const LIMIT: usize = 16_384;
/// New first binds between two writes of the list: a run the watchdog ends loses at most these.
const WRITE_EVERY: usize = 64;

pub(crate) use baremetal_platform::thread::pool_size;

/// How long a frame may run, from its first new host pipeline, before pipelines whose shaders
/// are not translated yet are put off ([`FrameBudget`]): well under the title's 30 s watchdog.
pub(crate) const FIRST_BIND_BUDGET: Duration = Duration::from_secs(10);

/// Wait cap when [`pipeline_wait_enabled`] (`create_*_pipeline_within` uses `recv_timeout`; no forever).
pub(crate) const PIPELINE_WAIT_CAP: Duration = Duration::from_secs(120);

/// `BAREMETAL_PIPELINE_WAIT=1`: wait up to [`PIPELINE_WAIT_CAP`] instead of putting pipelines off.
pub fn pipeline_wait_enabled() -> bool {
    std::env::var("BAREMETAL_PIPELINE_WAIT").is_ok_and(|v| v.trim() == "1")
}

/// When the current frame made its first new host pipeline. Wall time, not time spent making
/// pipelines: the frame's thread also translates inline elsewhere (rectangle lists, extra
/// parameters, thread counts), and the watchdog counts all of it.
pub(crate) struct FrameBudget {
    frame: u64,
    started: Option<Instant>,
    /// [`FrameBudget::spend`] was called for this frame: none of its budget is left, whatever
    /// time has passed, and a compile crashed Metal's compiler to take it.
    crashed: bool,
}

impl FrameBudget {
    pub(crate) const fn new() -> Self {
        FrameBudget { frame: 0, started: None, crashed: false }
    }

    /// What frame `frame`, making a new pipeline at `now`, has left of `budget` since its first
    /// (zero: spent). [`pipeline_wait_enabled`] returns [`PIPELINE_WAIT_CAP`] unless crashed.
    pub(crate) fn left(&mut self, frame: u64, now: Instant, budget: Duration) -> Duration {
        if frame != self.frame || self.started.is_none() {
            *self = FrameBudget { frame, started: Some(now), crashed: false };
        }
        if self.crashed {
            return Duration::ZERO;
        }
        if pipeline_wait_enabled() {
            return PIPELINE_WAIT_CAP;
        }
        self.started.map_or(budget, |t| budget.saturating_sub(now.saturating_duration_since(t)))
    }

    /// Spends what frame `frame` has left of its budget: [`Self::left`] is zero for it from `now`
    /// on, and the next frame starts with the full budget again, as one that never spends. A
    /// compile that crashed Metal's compiler spends its frame: the frame's other new pipelines
    /// are put off rather than each paying a crash of its own (issue #181).
    pub(crate) fn spend(&mut self, frame: u64, now: Instant) {
        if frame != self.frame || self.started.is_none() {
            *self = FrameBudget { frame, started: Some(now), crashed: false };
        }
        self.crashed = true;
    }

    /// Whether a compile that crashed Metal's compiler spent this frame, rather than the frame
    /// running out of time. The compiler service may be down for the rest of such a frame, so it
    /// gets no new pipeline at all; a frame merely past its time still gets the short wait a
    /// pipeline the archive holds takes. False for the next frame.
    pub(crate) fn spent_by_crash(&self) -> bool {
        self.crashed
    }
}

/// The remaining wall time since the frame first asked for a non-screen graphics pipeline.
#[cfg(target_os = "macos")]
pub(crate) fn graphics_compile_wait(screen: bool, ordinary: Duration) -> Duration {
    if pipeline_wait_enabled() {
        return PIPELINE_WAIT_CAP;
    }
    use std::sync::{Mutex, OnceLock};
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    static FRAME: Mutex<FrameBudget> = Mutex::new(FrameBudget::new());
    let limit = *LIMIT.get_or_init(|| {
        baremetal_core::switches::GRAPHICS_BUDGET_MS.var().ok()?.trim().parse::<u64>()
            .ok().map(Duration::from_millis)
    });
    let frame = crate::frame::current();
    if let Some(limit) = limit
        && graphics_budget_applies(screen, frame)
    {
        let left = FRAME.lock().unwrap_or_else(|e| e.into_inner()).left(frame, Instant::now(), limit);
        return ordinary.min(left);
    }
    ordinary
}

#[cfg(target_os = "macos")]
fn graphics_budget_applies(screen: bool, frame: u64) -> bool {
    !screen && frame >= 300
}

/// Two queues: the shaders earlier runs bound first, then the others.
pub(crate) struct Queue<T> {
    lists: Mutex<(VecDeque<T>, VecDeque<T>)>,
    ready: Condvar,
}

impl<T> Queue<T> {
    pub(crate) const fn new() -> Self {
        Queue { lists: Mutex::new((VecDeque::new(), VecDeque::new())), ready: Condvar::new() }
    }

    pub(crate) fn push(&self, item: T, bound_before: bool) {
        let mut l = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        if bound_before { l.0.push_back(item) } else { l.1.push_back(item) }
        self.ready.notify_one();
    }

    /// The next shader, waiting for one.
    pub(crate) fn pop(&self) -> T {
        let mut l = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = l.0.pop_front().or_else(|| l.1.pop_front()) {
                return item;
            }
            l = self.ready.wait(l).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The list of first binds: what the last runs bound, then what this one binds that they did not.
#[derive(Default)]
pub(crate) struct FirstBinds {
    known: HashSet<String>,
    order: Vec<String>,
    /// Entries in the file as last written (or read).
    written: usize,
}

impl FirstBinds {
    /// The list in `text` (one short hash per line; anything else is skipped).
    pub(crate) fn parse(text: &str) -> Self {
        let mut list = FirstBinds::default();
        for line in text.lines().map(str::trim) {
            if line.len() == 16 && line.bytes().all(|b| b.is_ascii_hexdigit()) {
                list.add(line);
            }
        }
        list.written = list.order.len();
        list
    }

    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    pub(crate) fn contains(&self, hash: &str) -> bool {
        self.known.contains(hash)
    }

    /// Adds `hash`; whether it was new.
    pub(crate) fn add(&mut self, hash: &str) -> bool {
        if self.order.len() >= LIMIT || !self.known.insert(hash.to_owned()) {
            return false;
        }
        self.order.push(hash.to_owned());
        true
    }

    /// The text to write, if enough is new since the last write.
    pub(crate) fn due(&mut self) -> Option<String> {
        if self.order.len() < self.written + WRITE_EVERY {
            return None;
        }
        self.flush()
    }

    /// The text to write if any new binds arrived since the last write, marking them written.
    pub(crate) fn flush(&mut self) -> Option<String> {
        if self.order.len() <= self.written {
            return None;
        }
        self.written = self.order.len();
        Some(self.order.iter().map(|h| format!("{h}\n")).collect())
    }
}

/// Writes `text` to `path` through a temporary name. Failures are not fatal: the next run
/// prewarms in the title's order.
pub(crate) fn write(path: &Path, text: &str) {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The folder of kept containers: beside the list of first binds, outside the build folders, so
/// it outlives a changed translator. `None` with the shader cache off.
pub(crate) fn kept_dir() -> Option<PathBuf> {
    Some(crate::shader_cache::first_binds_file()?.parent()?.join("containers"))
}

/// Keeps `container` in `dir` under `hash` (its short hash), once, through a temporary name. A
/// container kept before gets the time of this use instead: the prewarm before the title
/// (`baremetal`'s `warm::before_title`) takes the containers the last runs used, by that time.
/// Failures are not fatal: a warm-up translates what was kept, the run the rest.
pub(crate) fn keep(dir: &Path, hash: &str, container: &[u8]) {
    let path = dir.join(hash);
    if container.is_empty() {
        return;
    }
    if path.exists() {
        let _ = std::fs::File::options().write(true).open(&path).and_then(|f| f.set_modified(std::time::SystemTime::now()));
        return;
    }
    let tmp = dir.join(format!("{hash}.{}.tmp", std::process::id()));
    let made = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&tmp, container))
        .and_then(|()| std::fs::rename(&tmp, &path));
    if made.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The kept containers' files in `dir`: those named by a short hash.
pub(crate) fn kept(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.len() == 16 && n.bytes().all(|b| b.is_ascii_hexdigit())))
        .collect();
    files.sort();
    files
}

/// The container kept in `file`; `None` if its bytes are not the ones its name says (cut short
/// or damaged).
pub(crate) fn read_kept(file: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(file).ok()?;
    (file.file_name()?.to_str()? == &blake3::hash(&bytes).to_hex()[..16]).then_some(bytes)
}

/// Where the mesh+pixel pairs a run linked are noted ([`keep_pair`]), beside [`kept_dir`].
pub(crate) fn pairs_dir() -> Option<PathBuf> {
    Some(crate::shader_cache::first_binds_file()?.parent()?.join("linked-pairs"))
}

/// Notes that a run linked the mesh container `mesh` to the pixel container `pixel` (short hashes,
/// as [`keep`] names them; `None` for no pixel program): an empty file named `<mesh>-<pixel>`,
/// or `<mesh>-none`, dated by this use. Failures are not fatal.
pub(crate) fn keep_pair(dir: &Path, mesh: &str, pixel: Option<&str>) {
    let path = dir.join(format!("{mesh}-{}", pixel.unwrap_or("none")));
    let file = std::fs::create_dir_all(dir).and_then(|()| std::fs::File::options().create(true).append(true).open(&path));
    if let Ok(f) = file {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// The pairs noted in `dir` ([`keep_pair`]), as the short hashes of the mesh and pixel containers.
pub(crate) fn pairs(dir: &Path) -> Vec<(String, Option<String>)> {
    let short = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut pairs: Vec<(String, Option<String>)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let (mesh, pixel) = name.split_once('-')?;
            let pixel = (pixel != "none").then(|| pixel.to_string());
            (short(mesh) && pixel.as_deref().is_none_or(short)).then(|| (mesh.to_string(), pixel))
        })
        .collect();
    pairs.sort();
    pairs
}

#[cfg(target_os = "macos")]
pub(crate) use baremetal_platform::thread::lower_priority;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_pairs_are_noted_once_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let pairs = dir.path().join("linked-pairs");
        keep_pair(&pairs, "00000000000000aa", Some("00000000000000bb"));
        keep_pair(&pairs, "00000000000000aa", Some("00000000000000bb"));
        keep_pair(&pairs, "00000000000000cc", None);
        std::fs::write(pairs.join("00000000000000dd-short"), b"").unwrap();
        assert_eq!(
            super::pairs(&pairs),
            [
                ("00000000000000aa".to_string(), Some("00000000000000bb".to_string())),
                ("00000000000000cc".to_string(), None),
            ]
        );
    }

    #[test]
    fn shaders_bound_before_come_first() {
        let q = Queue::new();
        q.push("a", false);
        q.push("b", true);
        q.push("c", false);
        q.push("d", true);
        assert_eq!([q.pop(), q.pop(), q.pop(), q.pop()], ["b", "d", "a", "c"]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn graphics_budget_leaves_screen_passes_and_startup_alone() {
        assert!(!graphics_budget_applies(false, 299));
        assert!(!graphics_budget_applies(true, 300));
        assert!(graphics_budget_applies(false, 300));
        let mut budget = FrameBudget::new();
        let now = Instant::now();
        let limit = Duration::from_millis(25);
        assert_eq!(budget.left(300, now, limit), limit);
        assert_eq!(budget.left(300, now + Duration::from_millis(19), limit), Duration::from_millis(6));
        assert_eq!(budget.left(300, now + limit, limit), Duration::ZERO);
        assert_eq!(budget.left(301, now + limit, limit), limit);
    }

    /// Serialises tests that set `BAREMETAL_PIPELINE_WAIT`.
    #[cfg(target_os = "macos")]
    static PIPELINE_WAIT_TEST: Mutex<()> = Mutex::new(());

    #[cfg(target_os = "macos")]
    #[test]
    fn pipeline_wait_default_leaves_ordinary_wait() {
        let _lock = PIPELINE_WAIT_TEST.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: held under PIPELINE_WAIT_TEST; no other thread reads this switch here.
        unsafe { std::env::remove_var("BAREMETAL_PIPELINE_WAIT") };
        assert!(!pipeline_wait_enabled());
        let ordinary = Duration::from_millis(7);
        assert_eq!(graphics_compile_wait(true, ordinary), ordinary);
        let mut budget = FrameBudget::new();
        let now = Instant::now();
        let limit = Duration::from_millis(25);
        assert_eq!(budget.left(1, now, limit), limit);
        assert_eq!(budget.left(1, now + Duration::from_millis(20), limit), Duration::from_millis(5));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pipeline_wait_overrides_compile_wait_budget() {
        let _lock = PIPELINE_WAIT_TEST.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: held under PIPELINE_WAIT_TEST; restored before unlock.
        unsafe { std::env::set_var("BAREMETAL_PIPELINE_WAIT", "1") };
        assert!(pipeline_wait_enabled());
        assert_eq!(graphics_compile_wait(false, Duration::from_millis(1)), PIPELINE_WAIT_CAP);
        assert_eq!(graphics_compile_wait(true, Duration::from_millis(1)), PIPELINE_WAIT_CAP);
        let mut budget = FrameBudget::new();
        let now = Instant::now();
        let limit = Duration::from_millis(25);
        assert_eq!(budget.left(500, now, limit), PIPELINE_WAIT_CAP);
        assert_eq!(budget.left(500, now + Duration::from_secs(60), limit), PIPELINE_WAIT_CAP);
        budget.spend(500, now);
        assert!(budget.left(500, now, limit).is_zero(), "a crash still spends the frame");
        unsafe { std::env::remove_var("BAREMETAL_PIPELINE_WAIT") };
        assert!(!pipeline_wait_enabled());
    }

    #[test]
    fn each_frame_has_its_own_budget() {
        let mut b = FrameBudget::new();
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let budget = Duration::from_millis(100);
        assert_eq!(b.left(5, at(0), budget), budget);
        assert_eq!(b.left(5, at(99), budget), Duration::from_millis(1));
        assert!(b.left(5, at(100), budget).is_zero());
        // The next frame starts from its own first pipeline.
        assert_eq!(b.left(6, at(150), budget), budget);
        assert!(!b.left(6, at(249), budget).is_zero());
        assert!(b.left(6, at(250), budget).is_zero());
    }

    #[test]
    fn a_spent_frame_starts_the_next_one_whole() {
        // A compile that crashed Metal's compiler spends the frame's budget (issue #181: nine
        // crashes held one frame for 7.3 s): the rest of that frame's new pipelines are put off,
        // and the next frame tries again with the full budget, as one that never spent. A frame
        // that is merely past its time is told apart: it still gets the short wait a pipeline the
        // archive holds takes.
        let mut b = FrameBudget::new();
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let budget = Duration::from_millis(100);
        // A frame that has made no pipeline yet can spend too.
        b.spend(4, at(0));
        assert!(b.left(4, at(0), budget).is_zero());
        assert!(b.spent_by_crash());
        assert_eq!(b.left(5, at(10), budget), budget);
        assert!(!b.spent_by_crash(), "the next frame is not spent by the crash");
        assert_eq!(b.left(5, at(99), budget), Duration::from_millis(11));
        b.spend(5, at(99));
        assert!(b.left(5, at(99), budget).is_zero());
        assert!(b.left(5, at(150), budget).is_zero(), "spent outlasts the frame's remaining time");
        assert!(b.spent_by_crash());
        assert_eq!(b.left(6, at(200), budget), budget);
        assert!(!b.spent_by_crash());
        // A frame that runs out of time is spent too, but not by a crash.
        assert_eq!(b.left(6, at(249), budget), Duration::from_millis(51));
        assert!(b.left(6, at(300), budget).is_zero());
        assert!(!b.spent_by_crash(), "a frame out of time did not crash");
    }


    #[test]
    fn the_list_keeps_earlier_runs_and_adds_this_ones() {
        let mut list = FirstBinds::parse("00000000000000aa\nnot a hash\n00000000000000bb\n");
        assert!(list.contains("00000000000000aa") && list.contains("00000000000000bb"));
        assert!(!list.add("00000000000000aa"));
        assert_eq!(list.due(), None);
        for n in 0..WRITE_EVERY {
            assert!(list.add(&format!("{n:016x}")));
        }
        let text = list.due().expect("64 new binds");
        assert!(text.starts_with("00000000000000aa\n00000000000000bb\n0000000000000000\n"));
        assert_eq!(list.due(), None);
        // A second run reads what the first wrote.
        let again = FirstBinds::parse(&text);
        assert_eq!(again.order.len(), 2 + WRITE_EVERY);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first-binds.txt");
        write(&path, &text);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn flush_writes_tail_entries_under_write_every_and_is_noop_when_clean() {
        let mut list = FirstBinds::parse("00000000000000aa\n");
        assert_eq!(list.flush(), None, "parsed entries are already written");
        for n in 0..5 {
            assert!(list.add(&format!("{n:016x}")));
        }
        assert_eq!(list.due(), None, "below WRITE_EVERY does not trigger periodic due()");
        let text = list.flush().expect("flush writes tail entries under WRITE_EVERY");
        assert_eq!(
            text,
            "00000000000000aa\n0000000000000000\n0000000000000001\n0000000000000002\n0000000000000003\n0000000000000004\n"
        );
        assert_eq!(list.flush(), None, "second flush is a no-op when already flushed");
        assert_eq!(list.due(), None);
    }

    #[test]
    fn kept_containers_read_back_and_damaged_ones_do_not() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("containers");
        let short = |b: &[u8]| blake3::hash(b).to_hex()[..16].to_owned();
        let (a, b) = (b"one container".as_slice(), b"another".as_slice());
        keep(&store, &short(a), a);
        keep(&store, &short(b), b);
        // Kept once: a second run leaves the file's bytes alone, and dates it to its use.
        std::fs::write(store.join(short(b)), b"cut").unwrap();
        let old = std::time::SystemTime::now() - Duration::from_secs(3 * 24 * 3600);
        std::fs::File::options().write(true).open(store.join(short(b))).unwrap().set_modified(old).unwrap();
        keep(&store, &short(b), b);
        let used = std::fs::metadata(store.join(short(b))).unwrap().modified().unwrap();
        assert!(used > old + Duration::from_secs(24 * 3600), "a second use dates the kept file");
        // Nothing to keep, and a file that is no container's.
        keep(&store, &short(b""), b"");
        std::fs::write(store.join("notes.txt"), b"x").unwrap();
        let files = kept(&store);
        assert_eq!(files.len(), 2);
        let read: Vec<Option<Vec<u8>>> = files.iter().map(|f| read_kept(f)).collect();
        assert!(read.contains(&Some(a.to_vec())) && read.contains(&None), "{read:?}");
        assert!(kept(&dir.path().join("absent")).is_empty());
    }
}
