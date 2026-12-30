//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of baremetal keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `baremetal-pipeline`'s content-addressed cache, which
//! writes them atomically. Each entry starts with the blake3 sum of the rest,
//! as in `baremetal_metal::disk`: an entry that is damaged, cut short or does
//! not read back is translated again and rewritten. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `baremetal translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use baremetal_pipeline::{Cache, Converter};
use baremetal_shader::emit::{HostShader, StaticSampler, UserData};
use baremetal_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let dir = dir.join(&blake3::Hash::from(*build()).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// The native host's translations: a folder of their own ([`use_native_cache`]).
static NATIVE: OnceLock<Cache> = OnceLock::new();

/// Paths under the native shader cache root `parent` for translator key `build`: the build's own
/// folder (for [`LAST_USED`] and pruning), its `translated` store, and the shared `metal` folder.
///
/// `metal` sits beside the build folders (with [`FIRST_BINDS_FILE`] and `containers`), not inside
/// `build`: `baremetal_metal::disk` keys libraries by DXIL, root layout and converter, and crash
/// markers by OS build and stage DXIL, and `MTLBinaryArchive` keys compiled pipelines from those
/// converted libraries. Sharing `metal` keeps every pipeline whose translated DXIL is
/// byte-identical warm across a translator change (#19).
pub(crate) fn native_cache_paths(
    parent: &std::path::Path,
    build: &[u8; 32],
) -> (PathBuf, PathBuf, PathBuf) {
    let dir = parent.join(&blake3::Hash::from(*build).to_hex()[..16]);
    let translated = dir.join("translated");
    let metal = parent.join("metal");
    (dir, translated, metal)
}

/// Keeps the native host's translations in a folder of `dir` from now on (one per translator,
/// like [`use_shader_cache`]), and the Metal libraries and binary pipeline archive in `<dir>/metal`
/// beside the build folders so unchanged DXIL stays warm across translator changes. Does nothing
/// with `BAREMETAL_NO_SHADER_CACHE` set. `None` if it is off or the folder cannot be opened.
pub fn use_native_cache(dir: PathBuf) -> Option<PathBuf> {
    if std::env::var_os("BAREMETAL_NO_SHADER_CACHE").is_some_and(|v| !v.is_empty() && v != "0") {
        tracing::info!("native shader cache off (BAREMETAL_NO_SHADER_CACHE)");
        return None;
    }
    let parent = dir;
    let (dir, translated, metal) = native_cache_paths(&parent, build());
    #[cfg(not(target_os = "macos"))]
    let _ = &metal;
    match Cache::open(translated) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "native shader cache");
            let _ = NATIVE.set(cache);
            let _ = FIRST_BINDS.set(parent.join(FIRST_BINDS_FILE));
            let _ = std::fs::write(dir.join(LAST_USED), TREE);
            #[cfg(target_os = "macos")]
            baremetal_metal::disk::use_dir(metal.clone());
            // Deleting a build's ~20,000 entries takes a while: not on the start-up path.
            let (keep, current) = (parent.clone(), dir.clone());
            let _ = std::thread::Builder::new()
                .name("shader-cache-prune".into())
                .spawn(move || {
                    prune(&keep, &current, KEEP_BUILDS);
                    #[cfg(target_os = "macos")]
                    baremetal_metal::disk::prune(&metal);
                });
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no native shader cache");
            None
        }
    }
}

/// The containers the native host bound, by their short hash, one per line, in the order of
/// their first bind (`pipeline::prewarm` reads it to translate those first). Beside the build
/// folders: it names containers, not translations, so it outlives a changed translator.
static FIRST_BINDS: OnceLock<PathBuf> = OnceLock::new();
const FIRST_BINDS_FILE: &str = "first-binds.txt";

/// Where the native host keeps its list of first binds, if the cache is on.
pub fn first_binds_file() -> Option<&'static std::path::Path> {
    FIRST_BINDS.get().map(PathBuf::as_path)
}

/// Written into a build folder each time a run opens it: its time orders the folders for [`prune`],
/// and it holds [`TREE`].
const LAST_USED: &str = "last-used";
/// The source tree this binary was built from. Several trees share the cache folder. With only
/// the newest builds kept, a run from one tree deleted another tree's translations an hour after
/// they were last used, a folder warmed ahead of a queued run (`baremetal translate --cache`)
/// among them, so that run translated everything again.
const TREE: &str = env!("CARGO_MANIFEST_DIR");
/// A tree's newest build folder used within this is kept, whatever the other trees build.
const TREE_KEPT: std::time::Duration = std::time::Duration::from_secs(24 * 3600);
/// Build folders kept: this build's and the newest others.
const KEEP_BUILDS: usize = 3;

/// A folder stamped this recently is never deleted: another run (the other `game-run.sh` slot
/// shares the cache folder) may still be using it.
const IN_USE: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// Deletes the build folders of `parent` (named by 16 hex digits) but the `keep` used last,
/// `current` always among them, any stamped within [`IN_USE`], and each tree's newest stamped
/// within [`TREE_KEPT`]. A folder never stamped counts by its own time.
fn prune(parent: &std::path::Path, current: &std::path::Path, keep: usize) {
    prune_at(parent, current, keep, std::time::SystemTime::now());
}

fn prune_at(parent: &std::path::Path, current: &std::path::Path, keep: usize, now: std::time::SystemTime) {
    let Ok(entries) = std::fs::read_dir(parent) else { return };
    let mut builds: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.len() == 16 && n.bytes().all(|b| b.is_ascii_hexdigit()))
        })
        .map(|p| {
            let used = std::fs::metadata(p.join(LAST_USED)).or_else(|_| std::fs::metadata(&p)).and_then(|m| m.modified());
            (used.unwrap_or(std::time::UNIX_EPOCH), p)
        })
        .collect();
    builds.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut kept = usize::from(builds.iter().any(|(_, p)| p == current));
    let mut trees = std::collections::HashSet::new();
    for (used, p) in builds {
        let tree = std::fs::read_to_string(p.join(LAST_USED)).unwrap_or_default();
        let newest_of_tree = !tree.is_empty() && trees.insert(tree);
        if p == current
            || now.duration_since(used).is_ok_and(|age| age < IN_USE)
            || (newest_of_tree && now.duration_since(used).is_ok_and(|age| age < TREE_KEPT))
        {
            continue;
        }
        if kept < keep {
            kept += 1;
            continue;
        }
        tracing::info!(dir = %p.display(), "deleting an old build's shader cache");
        let _ = std::fs::remove_dir_all(&p);
    }
}

/// A translation for the native host, from the cache when there is one. `settings` is whatever
/// else the translation depends on besides the container (its options); the closure translates.
pub fn native_shader(
    container: &[u8],
    settings: &str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let Some(cache) = NATIVE.get() else {
        return translate(container);
    };
    let started = std::time::Instant::now();
    let (made, hit) = cached(cache, &native_key(settings), container, translate);
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        let (hash, stage) = translation_names(container, &made);
        tracing::info!(ms, hit, size = container.len(), hash = %hash, stage = %stage, "native shader translation");
    }
    made
}

/// What the slow-translation line names a translation by: the container's short hash (as the
/// pipeline lines print it, `Shader::hash`) and the stage it was translated as, or `refused`.
pub(crate) fn translation_names(container: &[u8], made: &Result<HostShader, String>) -> (String, String) {
    let stage = made.as_ref().map_or_else(|_| "refused".to_string(), |s| format!("{:?}", s.stage));
    (blake3::hash(container).to_hex()[..16].to_string(), stage)
}

/// The native host's build key for translations made with `settings`: [`build`] and the settings.
fn native_key(settings: &str) -> [u8; 32] {
    *blake3::Hasher::new().update(build()).update(settings.as_bytes()).finalize().as_bytes()
}

/// Whether the native host's cache holds the translation of `container` with `settings` (as
/// [`native_shader`] would key it), without reading or translating it.
pub fn native_present(container: &[u8], settings: &str) -> bool {
    let Some(cache) = NATIVE.get() else { return false };
    let converter = Translate { translate: |_: &[u8]| Err::<HostShader, String>(String::new()), ran: AtomicBool::new(false) };
    let input = [&native_key(settings)[..], container].concat();
    cache.path_for(&baremetal_pipeline::CacheKey::new(&converter, &input)).is_file()
}

/// Shaders found in the cache and translated since the start (both hosts). The slow-translation
/// log line shows only translations of 20 ms or more, which a hit never is.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What a translation depends on besides its container: the translator
/// (`baremetal_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings: the loop limit, which a diagnostics build can
/// change at run time, and the translator's environment switches
/// ([`baremetal_shader::emit::TRANSLATION_SWITCHES`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = baremetal_shader::emit::loop_limit();
        if limit != baremetal_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "BAREMETAL_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let switches = baremetal_shader::emit::translation_switches();
        if !switches.is_empty() {
            tracing::warn!(
                switches = switches.trim_end().replace('\n', " "),
                "translation switches set: translations are cached apart from those made without them"
            );
        }
        key(baremetal_shader::SOURCE_HASH, ENCODING, limit, switches)
    })
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32, switches: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(switches.as_bytes());
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `BAREMETAL_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("BAREMETAL_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there (#30).
/// `BAREMETAL_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("BAREMETAL_BIAS_AS_GRADIENTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `BAREMETAL_NARROW_WAVES=0` or `1` overrides.
fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("BAREMETAL_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

pub(crate) fn under_wine() -> bool {
    false
}

/// [`build`] for translations with host workarounds (atomic locks, bias
/// as gradients, narrow waves): their own cache entries, one per
/// combination.
fn options_build(locks: bool, bias: bool, narrow: bool) -> &'static [u8; 32] {
    static BUILDS: [OnceLock<[u8; 32]>; 8] = [const { OnceLock::new() }; 8];
    let n = usize::from(locks) | usize::from(bias) << 1 | usize::from(narrow) << 2;
    BUILDS[n].get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(build());
        if locks {
            h.update(b"atomic locks");
        }
        if bias {
            h.update(b"bias as gradients");
        }
        if narrow {
            h.update(b"narrow waves");
        }
        *h.finalize().as_bytes()
    })
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks").
    let options = baremetal_shader::emit::Options {
        volume_uav_range: false,
        frame_seconds_at: None,
        view_marks: true,
        atomic_locks: atomic_locks(),
        bias_as_gradients: bias_as_gradients(),
        narrow_waves: narrow_waves(),
        // The host's waves are the console's size.
        wave32_host: false,
        // The paired form is for 32-lane hosts.
        paired_waves: false,
        native_wave32: false,
        // The D3D12 host copies title memory: it needs the pages marked.
        zero_copy_memory: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        hw_rt: false,
        builder_fenced: false,
        shadow_occlusion: false,
        particle_local_waves: false,
        // Multi-wave lowerings are for a 32-lane host only.
        no_if_convert: false,
        no_console_flow: false,
        no_sync_loops: false,
        no_comm_waves: false,
        // An A/B of the native host's barrier forms (#323).
        barrier_fence: baremetal_shader::emit::BarrierFence::Translator,
        lds_bounds: false,
        lds_first_init: false,
        wide_loop_exits: false,
        water_tile_lighting: false,
        quad_sample_mask: false,
        // Native 16-bit multiply-adds are measured on the Metal host only (#708).
        native_f16: false,
        // Fast reciprocals are measured on the Metal host only (zverdvd 68f0d31ad).
        rcp_fast: false,
        // Conservative HiZ minimum gathers are measured on the Metal host only (zverdvd 497a18deb).
        min_gather_samples: false,
        extra_params: 0,
        // `DispatchX` runs thread counts as group counts here (`list::dispatch_x`).
        thread_counts: false,
        // shortcut: this key has no options; integer targets are made on the native host only.
        integer_targets: 0,
        pixel_reads: None,
        // Apple9 fast shader math stays OFF on this path: it is enabled for the native host's
        // translations (`native::shaders::options`) and baked into the offline shader cache there.
        f16_lean: false,
        fast_minmax: false,
        fast_legacy_mul: false,
        shader_clean: 0,
        // Companion sampler-words table (`t3, space 2`) is enabled for #11 sampler-dword reads.
        sampler_words: true,
    };
    let translate =
        |c: &[u8]| baremetal_shader::emit::translate_with(c, options).map_err(|e| e.to_string());
    let build = if options.atomic_locks || options.bias_as_gradients || options.narrow_waves {
        options_build(
            options.atomic_locks,
            options.bias_as_gradients,
            options.narrow_waves,
        )
    } else {
        build()
    };
    match CACHE.get() {
        Some(cache) => cached(cache, build, container, translate),
        None => (translate(container), false),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok(seal(encode(&(self.translate)(&input[32..]))))
    }
}

struct InFlightSlot<T> {
    state: Mutex<Option<T>>,
    done: Condvar,
}

fn shader_inflight() -> &'static Mutex<HashMap<PathBuf, Arc<InFlightSlot<Option<Result<HostShader, String>>>>>> {
    static MAP: OnceLock<Mutex<HashMap<PathBuf, Arc<InFlightSlot<Option<Result<HostShader, String>>>>>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

struct InFlightGuard {
    key: PathBuf,
    slot: Arc<InFlightSlot<Option<Result<HostShader, String>>>>,
    published: bool,
}

impl InFlightGuard {
    fn publish(&mut self, value: Result<HostShader, String>) {
        *self.slot.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(Some(value));
        self.published = true;
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.published {
            // Leader unwound without producing a result; wake waiters so one can retry.
            *self.slot.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
        }
        shader_inflight()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
        self.slot.done.notify_all();
    }
}

fn cached_inner(
    cache: &Cache,
    input: &[u8],
    container: &[u8],
    translate: &(impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync),
) -> (Result<HostShader, String>, bool) {
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(unseal(&b)?)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (translate(container), false)
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let probe = Translate {
        translate: |_: &[u8]| Err::<HostShader, String>(String::new()),
        ran: AtomicBool::new(false),
    };
    let path = cache.path_for(&baremetal_pipeline::CacheKey::new(&probe, &input));
    // Lock-free fast path for warm cache hits.
    if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(unseal(&b)?)) {
        HITS.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(path = %path.display(), "shader from the cache");
        return (shader, true);
    }
    // Singleflight dedup across concurrent misses for the exact same `(cache, build, settings, container)`.
    loop {
        let existing = {
            let mut map = shader_inflight().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = map.get(&path) {
                Ok(Arc::clone(slot))
            } else {
                let slot = Arc::new(InFlightSlot {
                    state: Mutex::new(None),
                    done: Condvar::new(),
                });
                map.insert(path.clone(), Arc::clone(&slot));
                Err(slot)
            }
        };
        match existing {
            Ok(slot) => {
                let mut guard = slot.state.lock().unwrap_or_else(|e| e.into_inner());
                while guard.is_none() {
                    guard = slot.done.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if let Some(res) = guard.as_ref().and_then(Option::as_ref) {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    return (res.clone(), true);
                }
                // Leader panicked before publishing: loop to become the new leader.
            }
            Err(slot) => {
                let mut guard = InFlightGuard {
                    key: path,
                    slot,
                    published: false,
                };
                let (res, hit) = cached_inner(cache, &input, container, &translate);
                guard.publish(res.clone());
                return (res, hit);
            }
        }
    }
}

const MAGIC: &[u8; 4] = b"VSH3";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    let s = match translation {
        Ok(s) => s,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory,
        memory_writes,
        view_addresses,
        sampler_words,
        heap,
        heap_writes,
        view_marks,
        uses_hw_rt,
        splits,
        table_entries,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5
            | u32::from(*sampler_words) << 6
            | u32::from(*uses_hw_rt) << 7,
    );
    word(&mut out, splits.len() as u32);
    for &(a, b) in splits {
        word(&mut out, a);
        word(&mut out, b);
    }
    word(&mut out, table_entries.len() as u32);
    for &(slot, n) in table_entries {
        word(&mut out, u32::from(slot));
        word(&mut out, n);
    }
    out
}

/// An entry: the blake3 sum of the encoding, then the encoding.
fn seal(encoding: Vec<u8>) -> Vec<u8> {
    [blake3::hash(&encoding).as_bytes().as_slice(), &encoding].concat()
}

/// The encoding in an entry; `None` if the sum does not match (a damaged or cut-short file).
fn unseal(entry: &[u8]) -> Option<&[u8]> {
    let (sum, encoding) = entry.split_at_checked(32)?;
    (blake3::hash(encoding).as_bytes() == sum).then_some(encoding)
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let memory = r.word()?;
    let n = r.word()? as usize;
    let mut splits = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        splits.push((r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut table_entries = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        table_entries.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(Ok(HostShader {
        splits,
        table_entries,
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        sampler_words: memory & 64 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
        uses_hw_rt: memory & 128 != 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            splits: vec![(3, 9), (4, 10)],
            table_entries: vec![(1, 7), (5, 130)],
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            sampler_words: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
            uses_hw_rt: false,
        }
    }

    #[test]
    fn slow_translations_name_their_hash_and_stage() {
        let container = b"a console container".as_slice();
        let (hash, stage) = translation_names(container, &Ok(shader()));
        assert_eq!(stage, "Ps");
        assert!(hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{hash}");
        let (again, refused) = translation_names(container, &Err("code at 0x10: a thing".into()));
        assert_eq!((again, refused.as_str()), (hash, "refused"));
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0.clone(), true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);

        // A cut-short refusal still decodes (to a shorter reason); the sum
        // makes it a miss, translated and rewritten.
        for e in walk(dir.path()) {
            let bytes = std::fs::read(&e).unwrap();
            std::fs::write(&e, &bytes[..bytes.len() - 1]).unwrap();
        }
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(fails.load(Ordering::Relaxed), 2);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 2);
    }

    /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit, the translation switches) makes
    /// another key, so no entry written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20, "");
        assert_eq!(k, key("0123456789abcdef", b"encoding", 1 << 20, ""));
        assert_ne!(k, key("0123456789abcdee", b"encoding", 1 << 20, ""));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20, ""));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19, ""));
        // A debug switch's translations are not those of a run without it.
        let with = |switches| key("0123456789abcdef", b"encoding", 1 << 20, switches);
        assert_eq!(k, with(""));
        assert_ne!(k, with("BAREMETAL_DEBUG_PS_RED=1\n"));
        assert_ne!(
            with("BAREMETAL_DEBUG_PS_RED=1\n"),
            with("BAREMETAL_DEBUG_VS_TRI=1\n")
        );
        assert_eq!(
            *build(),
            key(
                baremetal_shader::SOURCE_HASH,
                ENCODING,
                baremetal_shader::emit::loop_limit(),
                baremetal_shader::emit::translation_switches()
            )
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    /// Two runs of one build: each makes the key afresh and opens the folder anew, and the second
    /// finds what the first translated. Settings that change the output change the key.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_second_run_reads_the_first_runs_translations() {
        let dir = tempfile::tempdir().unwrap();
        let settings = || format!("{:?}", crate::native::shaders::options());
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let first = Cache::open(dir.path()).unwrap();
        let input = [&native_key(&settings())[..], b"container"].concat();
        let probe = Translate { translate: |_: &[u8]| Err::<HostShader, String>(String::new()), ran: AtomicBool::new(false) };
        let path = first.path_for(&baremetal_pipeline::CacheKey::new(&probe, &input));
        assert!(!path.is_file());
        assert_eq!(cached(&first, &native_key(&settings()), b"container", translate).1, false);
        // Where `native_present` looks: the entry `cached` wrote.
        assert!(path.is_file());
        drop(first);
        let second = Cache::open(dir.path()).unwrap();
        assert_eq!(cached(&second, &native_key(&settings()), b"container", translate).1, true);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        let rect = format!("{:?}", baremetal_shader::emit::Options { rect_list: true, ..crate::native::shaders::options() });
        assert_ne!(native_key(&settings()), native_key(&rect));
        // A pixel shader's integer-target variants are entries of their own.
        let int = |n| format!("{:?}", baremetal_shader::emit::Options { integer_targets: n, ..crate::native::shaders::options() });
        assert_eq!(int(0), format!("{:?}", crate::native::shaders::options()));
        assert_ne!(native_key(&int(0b10)), native_key(&int(0)));
        assert_ne!(native_key(&int(0b10)), native_key(&int(0b11)));
    }

    /// The current build and the two used last stay; older ones, by their stamp, go. Other
    /// folders and files are left alone.
    #[test]
    fn old_build_folders_are_pruned() {
        let dir = tempfile::tempdir().unwrap();
        let t = |s: u64| std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + s);
        let builds: Vec<PathBuf> = (0..5).map(|n| dir.path().join(format!("{n:016x}"))).collect();
        for (n, b) in builds.iter().enumerate() {
            std::fs::create_dir_all(b.join("translated")).unwrap();
            let f = std::fs::File::create(b.join(LAST_USED)).unwrap();
            f.set_modified(t(n as u64)).unwrap();
        }
        std::fs::create_dir(dir.path().join("not-a-build")).unwrap();
        std::fs::write(dir.path().join(FIRST_BINDS_FILE), b"x").unwrap();
        // The oldest is the one in use. Stamps are from 1970; a run within the hour keeps all.
        prune_at(dir.path(), &builds[0], 3, t(10));
        assert!(builds.iter().all(|b| b.exists()), "used within the hour");
        prune_at(dir.path(), &builds[0], 3, t(4 + 2 * 3600));
        let left: Vec<bool> = builds.iter().map(|b| b.exists()).collect();
        assert_eq!(left, [true, false, false, true, true]);
        assert!(dir.path().join("not-a-build").exists() && dir.path().join(FIRST_BINDS_FILE).exists());
    }

    /// Each tree's newest build stays for a day, whatever other trees build; its older builds and
    /// unstamped ones go as before.
    #[test]
    fn each_trees_newest_build_outlives_other_trees_runs() {
        let dir = tempfile::tempdir().unwrap();
        let t = |s: u64| std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + s);
        let builds: Vec<PathBuf> = (0..6).map(|n| dir.path().join(format!("{n:016x}"))).collect();
        // Oldest first: tree a's old build, tree a's new one, tree b's, three unstamped.
        for (n, (b, tree)) in builds.iter().zip(["a", "a", "b", "", "", ""]).enumerate() {
            std::fs::create_dir_all(b.join("translated")).unwrap();
            std::fs::write(b.join(LAST_USED), tree).unwrap();
            std::fs::File::options().write(true).open(b.join(LAST_USED)).unwrap().set_modified(t(n as u64)).unwrap();
        }
        // Two hours on, the newest unstamped build runs and keeps two others: before this, trees
        // a and b lost theirs.
        prune_at(dir.path(), &builds[5], 3, t(5 + 2 * 3600));
        let left: Vec<bool> = builds.iter().map(|b| b.exists()).collect();
        assert_eq!(left, [false, true, true, true, true, true]);
        // A day on, only the build in use and the two used last are left.
        prune_at(dir.path(), &builds[5], 3, t(5 + 25 * 3600));
        let left: Vec<bool> = builds.iter().map(|b| b.exists()).collect();
        assert_eq!(left, [false, false, false, true, true, true]);
    }

    /// Changing the translator moves `translated` to a fresh build folder so old `HostShader`
    /// outputs are never served, while `metal` stays shared beside the build folders and survives
    /// [`prune_at`].
    #[test]
    fn native_cache_separates_translations_by_build_and_shares_metal_folder() {
        let dir = tempfile::tempdir().unwrap();
        let (build_a, build_b) = ([1u8; 32], [2u8; 32]);
        let (dir_a, trans_a, metal_a) = native_cache_paths(dir.path(), &build_a);
        let (dir_b, trans_b, metal_b) = native_cache_paths(dir.path(), &build_b);
        assert_ne!(dir_a, dir_b);
        assert_ne!(trans_a, trans_b);
        assert_eq!(metal_a, dir.path().join("metal"));
        assert_eq!(metal_a, metal_b);

        let cache_a = Cache::open(&trans_a).unwrap();
        let cache_b = Cache::open(&trans_b).unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert!(!cached(&cache_a, &build_a, b"container", translate).1);
        assert!(cached(&cache_a, &build_a, b"container", translate).1);
        // Build B has its own `translated` store: it re-translates rather than reading build A's.
        assert!(!cached(&cache_b, &build_b, b"container", translate).1);
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        std::fs::create_dir_all(&metal_a).unwrap();
        std::fs::write(metal_a.join("pipelines-deadbeef.metalarchive"), b"kept").unwrap();
        let t = |s: u64| std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + s);
        for (n, b) in (0..5).map(|n| dir.path().join(format!("{n:016x}"))).enumerate() {
            std::fs::create_dir_all(b.join("translated")).unwrap();
            std::fs::File::create(b.join(LAST_USED))
                .unwrap()
                .set_modified(t(n as u64))
                .unwrap();
        }
        prune_at(dir.path(), &dir_b, KEEP_BUILDS, t(4 + 2 * 3600));
        assert_eq!(
            std::fs::read(metal_b.join("pipelines-deadbeef.metalarchive")).unwrap(),
            b"kept"
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH1"), None);
        assert_eq!(decode(b"VSH2"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    #[test]
    fn concurrent_misses_translate_once_via_singleflight() {
        use std::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::open(dir.path()).unwrap());
        let build = [0x5Au8; 32];
        let container: Arc<[u8]> = Arc::from(b"concurrent-ps-container".as_slice());
        let runs = Arc::new(AtomicU64::new(0));
        let start = Arc::new(Barrier::new(4));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let cache = Arc::clone(&cache);
            let container = Arc::clone(&container);
            let runs = Arc::clone(&runs);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                cached(&cache, &build, &container, |_| {
                    runs.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    Ok(shader())
                })
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            runs.load(Ordering::Relaxed),
            1,
            "concurrent misses for the same shader key must translate exactly once"
        );
        for (res, _) in &results {
            assert_eq!(res, &Ok(shader()));
        }
        assert_eq!(
            results.iter().filter(|(_, hit)| !*hit).count(),
            1,
            "exactly one leader thread should report hit=false"
        );
        assert_eq!(
            results.iter().filter(|(_, hit)| *hit).count(),
            3,
            "all follower threads should receive hit=true from singleflight"
        );

        // A leader panic must clean up the in-flight slot and allow a waiter to retry cleanly.
        let panic_container: Arc<[u8]> = Arc::from(b"panic-ps-container".as_slice());
        let panic_runs = Arc::new(AtomicU64::new(0));
        let entered = Arc::new(Barrier::new(2));
        let c1 = Arc::clone(&cache);
        let pc1 = Arc::clone(&panic_container);
        let pr1 = Arc::clone(&panic_runs);
        let e1 = Arc::clone(&entered);
        let t_panic = std::thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                cached(&c1, &build, &pc1, |_| {
                    pr1.fetch_add(1, Ordering::Relaxed);
                    e1.wait();
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    panic!("simulated translator panic");
                })
            }));
        });
        entered.wait();
        let (recovered, hit) = cached(&cache, &build, &panic_container, |_| {
            panic_runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        });
        t_panic.join().unwrap();
        assert_eq!(recovered, Ok(shader()));
        assert!(!hit, "follower promoted after leader panic translates and reports hit=false");
        assert_eq!(panic_runs.load(Ordering::Relaxed), 2);
    }
}
