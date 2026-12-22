//! On-disk cache for linked mesh+pixel shader translations (`#112`).
//!
//! `Shader::native_linked` links a mesh shader to a specific pixel partner and runs
//! `baremetal_shader::emit::translate_fitted` (reordering outputs or splitting passes
//! to fit Metal's 32 KiB mesh output limit). Stored under `<native-shaders>/linked/<build>`
//! beside `containers` and `metal` so existing single-stage `translated` entries stay
//! untouched while linked mesh pairs survive restarts and invalidate automatically
//! whenever the translator, loop limit, translation switches, or this file's encoding
//! changes.

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use baremetal_pipeline::{Cache, CacheKey, Converter};
use baremetal_shader::emit::{Fitted, FittedMesh, HostShader, StaticSampler, UserData};
use baremetal_shader::{HwStage, RootType};

const MAGIC: &[u8; 4] = b"VLK2";
const REFUSED: &[u8; 4] = b"VLKE";
const LAST_USED: &str = "last-used";
const KEEP_BUILDS: usize = 3;
const IN_USE: Duration = Duration::from_secs(60 * 60);
const ENCODING: &[u8] = include_bytes!("linked_cache.rs");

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

static LINKED: OnceLock<Option<Cache>> = OnceLock::new();

fn active_cache() -> Option<&'static Cache> {
    LINKED
        .get_or_init(|| {
            let root = crate::shader_cache::first_binds_file()?.parent()?.join("linked");
            open_under(&root, build())
        })
        .as_ref()
}

fn open_under(root: &Path, build_key: &[u8; 32]) -> Option<Cache> {
    let hex = blake3::Hash::from(*build_key).to_hex();
    let dir = root.join(&hex[..16]);
    let cache = match Cache::open(&dir) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "no linked shader cache");
            return None;
        }
    };
    let _ = std::fs::write(dir.join(LAST_USED), b"");
    let (keep_root, current) = (root.to_path_buf(), dir);
    let _ = std::thread::Builder::new()
        .name("linked-cache-prune".into())
        .spawn(move || prune_at(&keep_root, &current, KEEP_BUILDS, SystemTime::now()));
    Some(cache)
}

fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        build_key(
            baremetal_shader::SOURCE_HASH,
            ENCODING,
            baremetal_shader::emit::loop_limit(),
            baremetal_shader::emit::translation_switches(),
        )
    })
}

fn build_key(translator: &str, encoding: &[u8], limit: u32, switches: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(switches.as_bytes());
    *h.finalize().as_bytes()
}

fn cache_input(build_key: &[u8; 32], settings: &str, mesh: &[u8], pixel: Option<&[u8]>) -> Vec<u8> {
    let settings_hash = *blake3::Hasher::new()
        .update(build_key)
        .update(settings.as_bytes())
        .finalize()
        .as_bytes();
    let ps = pixel.unwrap_or_default();
    let mut out = Vec::with_capacity(32 + 4 + mesh.len() + 1 + 4 + ps.len());
    out.extend_from_slice(&settings_hash);
    out.extend_from_slice(&(mesh.len() as u32).to_le_bytes());
    out.extend_from_slice(mesh);
    out.push(u8::from(pixel.is_some()));
    out.extend_from_slice(&(ps.len() as u32).to_le_bytes());
    out.extend_from_slice(ps);
    out
}

/// Whether the on-disk linked shader cache already holds an entry for `(mesh, pixel)`
/// under `settings`, without reading or translating it.
pub(crate) fn present(mesh: &[u8], pixel: Option<&[u8]>, settings: &str) -> bool {
    let Some(cache) = active_cache() else {
        return false;
    };
    present_in(cache, build(), settings, mesh, pixel)
}

fn present_in(
    cache: &Cache,
    build_key: &[u8; 32],
    settings: &str,
    mesh: &[u8],
    pixel: Option<&[u8]>,
) -> bool {
    let input = cache_input(build_key, settings, mesh, pixel);
    let converter = LinkConvert {
        translate: || Err::<FittedMesh, String>(String::new()),
        ran: AtomicBool::new(false),
    };
    cache.path_for(&CacheKey::new(&converter, &input)).is_file()
}

/// Loads `(mesh, pixel)` from the on-disk cache when available, else runs `translate`
/// and writes the sealed result (or refusal) atomically.
pub(crate) fn get_or_translate(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    settings: &str,
    translate: impl Fn() -> Result<FittedMesh, String> + Send + Sync,
) -> Result<FittedMesh, String> {
    let Some(cache) = active_cache() else {
        return translate();
    };
    let started = std::time::Instant::now();
    let (res, hit) = cached_in(cache, build(), settings, mesh, pixel, translate);
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        tracing::info!(
            ms,
            hit,
            mesh_size = mesh.len(),
            pixel_size = pixel.map_or(0, <[u8]>::len),
            "native linked mesh translation"
        );
    }
    res
}

struct LinkConvert<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn() -> Result<FittedMesh, String> + Send + Sync> Converter for LinkConvert<F> {
    fn id(&self) -> &'static str {
        "shader.linked_mesh"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok(seal(encode(&(self.translate)())))
    }
}

fn clone_fitted(m: &FittedMesh) -> FittedMesh {
    FittedMesh {
        passes: m.passes.clone(),
        pixel: m.pixel.clone(),
        fit: m.fit,
    }
}

fn clone_result(r: &Result<FittedMesh, String>) -> Result<FittedMesh, String> {
    match r {
        Ok(m) => Ok(clone_fitted(m)),
        Err(e) => Err(e.clone()),
    }
}

struct LinkedInFlightSlot {
    state: Mutex<Option<Option<Result<FittedMesh, String>>>>,
    done: Condvar,
}

fn linked_inflight() -> &'static Mutex<HashMap<PathBuf, Arc<LinkedInFlightSlot>>> {
    static MAP: OnceLock<Mutex<HashMap<PathBuf, Arc<LinkedInFlightSlot>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

struct LinkedInFlightGuard {
    key: PathBuf,
    slot: Arc<LinkedInFlightSlot>,
    published: bool,
}

impl LinkedInFlightGuard {
    fn publish(&mut self, value: Result<FittedMesh, String>) {
        *self.slot.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(Some(value));
        self.published = true;
    }
}

impl Drop for LinkedInFlightGuard {
    fn drop(&mut self) {
        if !self.published {
            *self.slot.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
        }
        linked_inflight()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
        self.slot.done.notify_all();
    }
}

fn cached_in_inner(
    cache: &Cache,
    input: &[u8],
    translate: &(impl Fn() -> Result<FittedMesh, String> + Send + Sync),
) -> (Result<FittedMesh, String>, bool) {
    let converter = LinkConvert {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, input) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "linked shader cache entry not written");
                break;
            }
        };
        if let Some(decoded) = std::fs::read(&path).ok().and_then(|b| decode(unseal(&b)?)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            return (decoded, hit);
        }
        let _ = std::fs::remove_file(&path);
    }
    (translate(), false)
}

fn cached_in(
    cache: &Cache,
    build_key: &[u8; 32],
    settings: &str,
    mesh: &[u8],
    pixel: Option<&[u8]>,
    translate: impl Fn() -> Result<FittedMesh, String> + Send + Sync,
) -> (Result<FittedMesh, String>, bool) {
    let input = cache_input(build_key, settings, mesh, pixel);
    let probe = LinkConvert {
        translate: || Err::<FittedMesh, String>(String::new()),
        ran: AtomicBool::new(false),
    };
    let path = cache.path_for(&CacheKey::new(&probe, &input));
    // Lock-free fast path for warm cache hits.
    if let Some(decoded) = std::fs::read(&path).ok().and_then(|b| decode(unseal(&b)?)) {
        return (decoded, true);
    }
    // Singleflight dedup across concurrent misses for the same `(cache, build, settings, mesh, pixel)`.
    loop {
        let existing = {
            let mut map = linked_inflight().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = map.get(&path) {
                Ok(Arc::clone(slot))
            } else {
                let slot = Arc::new(LinkedInFlightSlot {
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
                    return (clone_result(res), true);
                }
            }
            Err(slot) => {
                let mut guard = LinkedInFlightGuard {
                    key: path,
                    slot,
                    published: false,
                };
                let (res, hit) = cached_in_inner(cache, &input, &translate);
                guard.publish(clone_result(&res));
                return (res, hit);
            }
        }
    }
}

fn prune_at(parent: &Path, current: &Path, keep: usize, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut builds: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.len() == 16 && n.bytes().all(|b| b.is_ascii_hexdigit()))
        })
        .map(|p| {
            let used = std::fs::metadata(p.join(LAST_USED))
                .or_else(|_| std::fs::metadata(&p))
                .and_then(|m| m.modified());
            (used.unwrap_or(SystemTime::UNIX_EPOCH), p)
        })
        .collect();
    builds.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut kept = usize::from(builds.iter().any(|(_, p)| p == current));
    for (used, p) in builds {
        if p == current || now.duration_since(used).is_ok_and(|age| age < IN_USE) {
            continue;
        }
        if kept < keep {
            kept += 1;
            continue;
        }
        let _ = std::fs::remove_dir_all(&p);
    }
}

fn seal(encoding: Vec<u8>) -> Vec<u8> {
    [blake3::hash(&encoding).as_bytes().as_slice(), &encoding].concat()
}

fn unseal(entry: &[u8]) -> Option<&[u8]> {
    let (sum, encoding) = entry.split_at_checked(32)?;
    (blake3::hash(encoding).as_bytes() == sum).then_some(encoding)
}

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

fn encode_shader(out: &mut Vec<u8>, s: &HostShader) {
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
    let word = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(out, stage);
    word(out, dxil.len() as u32);
    out.extend_from_slice(dxil);
    word(out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(out, v);
        }
    }
    word(out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(out, v);
        }
    }
    word(out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        for val in [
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
        ] {
            word(out, val);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(out, slots.len() as u32);
        out.extend_from_slice(slots);
    }
    word(
        out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5
            | u32::from(*sampler_words) << 6
            | u32::from(*uses_hw_rt) << 7,
    );
    word(out, splits.len() as u32);
    for &(a, b) in splits {
        word(out, a);
        word(out, b);
    }
    word(out, table_entries.len() as u32);
    for &(slot, n) in table_entries {
        word(out, u32::from(slot));
        word(out, n);
    }
}

fn encode(linked: &Result<FittedMesh, String>) -> Vec<u8> {
    let m = match linked {
        Ok(m) => m,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let FittedMesh { passes, pixel, fit } = m;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    match *fit {
        Fitted::AsLinked => word(&mut out, 0),
        Fitted::Reordered { from, bytes } => {
            word(&mut out, 1);
            word(&mut out, from);
            word(&mut out, bytes);
        }
        Fitted::Split {
            from,
            excluded,
            bytes,
        } => {
            word(&mut out, 2);
            word(&mut out, from);
            word(&mut out, u32::from(excluded));
            word(&mut out, bytes);
        }
        Fitted::TooLarge { from, bytes } => {
            word(&mut out, 3);
            word(&mut out, from);
            word(&mut out, bytes);
        }
    }
    word(&mut out, passes.len() as u32);
    for pass in passes {
        encode_shader(&mut out, pass);
    }
    match pixel {
        None => out.push(0),
        Some(ps) => {
            out.push(1);
            encode_shader(&mut out, ps);
        }
    }
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn byte(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn list(&mut self) -> Option<Vec<u8>> {
        let n = self.word()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

fn decode_shader(r: &mut Reader<'_>) -> Option<HostShader> {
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
    let flags = r.word()?;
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
    Some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory: flags & 1 != 0,
        memory_writes: flags & 2 != 0,
        view_addresses: flags & 4 != 0,
        sampler_words: flags & 64 != 0,
        heap: flags & 8 != 0,
        heap_writes: flags & 16 != 0,
        view_marks: flags & 32 != 0,
        uses_hw_rt: flags & 128 != 0,
        splits,
        table_entries,
    })
}

fn decode(bytes: &[u8]) -> Option<Result<FittedMesh, String>> {
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let fit = match r.word()? {
        0 => Fitted::AsLinked,
        1 => Fitted::Reordered {
            from: r.word()?,
            bytes: r.word()?,
        },
        2 => Fitted::Split {
            from: r.word()?,
            excluded: u16::try_from(r.word()?).ok()?,
            bytes: r.word()?,
        },
        3 => Fitted::TooLarge {
            from: r.word()?,
            bytes: r.word()?,
        },
        _ => return None,
    };
    let n_passes = r.word()? as usize;
    if n_passes == 0 || n_passes > 64 {
        return None;
    }
    let mut passes = Vec::with_capacity(n_passes);
    for _ in 0..n_passes {
        passes.push(decode_shader(&mut r)?);
    }
    let pixel = match r.byte()? {
        0 => None,
        1 => Some(decode_shader(&mut r)?),
        _ => return None,
    };
    r.0.is_empty().then_some(Ok(FittedMesh { passes, pixel, fit }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn sample_shader(stage: HwStage, tag: &[u8]) -> HostShader {
        HostShader {
            stage,
            dxil: tag.to_vec(),
            user_data: vec![UserData {
                index: 3,
                slot: 2,
                root: RootType::Table,
                dword: 4,
            }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0])],
            root_cbvs: vec![0],
            root_srvs: vec![1, 2],
            root_uavs: vec![3],
            memory: true,
            memory_writes: false,
            view_addresses: true,
            sampler_words: true,
            heap: true,
            heap_writes: false,
            view_marks: false,
            uses_hw_rt: false,
            splits: vec![(1, 5)],
            table_entries: vec![(2, 16)],
        }
    }

    fn files(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(files(&p));
            } else {
                out.push(p);
            }
        }
        out
    }

    fn assert_same(a: &FittedMesh, b: &FittedMesh) {
        assert_eq!(a.passes, b.passes);
        assert_eq!(a.pixel, b.pixel);
        assert_eq!(a.fit, b.fit);
    }

    #[test]
    fn linked_entries_round_trip_across_fit_variants_refusals_and_damage() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let bkey = [0x42u8; 32];
        let settings = "opts=default;fit=true";
        let mesh = b"mesh-container-bytes";
        let ps = Some(b"pixel-container-bytes".as_slice());

        let expected = FittedMesh {
            passes: vec![
                sample_shader(HwStage::Ms, b"pass0"),
                sample_shader(HwStage::Ms, b"pass1"),
            ],
            pixel: Some(sample_shader(HwStage::Ps, b"ps0")),
            fit: Fitted::Split {
                from: 40_960,
                excluded: 32,
                bytes: 28_672,
            },
        };
        let runs = AtomicU64::new(0);
        let translate = || {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(FittedMesh {
                passes: expected.passes.clone(),
                pixel: expected.pixel.clone(),
                fit: expected.fit,
            })
        };

        assert!(!present_in(&cache, &bkey, settings, mesh, ps));
        let (first, hit1) = cached_in(&cache, &bkey, settings, mesh, ps, translate);
        assert!(!hit1);
        assert_same(&first.unwrap(), &expected);
        assert!(present_in(&cache, &bkey, settings, mesh, ps));

        let (second, hit2) = cached_in(&cache, &bkey, settings, mesh, ps, translate);
        assert!(hit2);
        assert_same(&second.unwrap(), &expected);
        assert_eq!(runs.load(Ordering::Relaxed), 1, "warm lookup read from disk");

        // Changing pixel partner or settings misses cleanly.
        assert!(!present_in(&cache, &bkey, settings, mesh, None));
        assert!(!present_in(&cache, &bkey, "opts=default;fit=false", mesh, ps));

        // Corrupting the on-disk entry triggers re-translation and heals the file.
        for path in files(dir.path()) {
            std::fs::write(path, b"VLK1 corrupted").unwrap();
        }
        let (healed, hit3) = cached_in(&cache, &bkey, settings, mesh, ps, translate);
        assert!(!hit3);
        assert_same(&healed.unwrap(), &expected);
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // Refusals round-trip without re-running the translator.
        let fails = AtomicU64::new(0);
        let fail = || {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<FittedMesh, String>("cannot link mesh+pixel".into())
        };
        let (r1, rh1) = cached_in(&cache, &bkey, settings, b"bad-mesh", None, fail);
        assert_eq!((r1.err(), rh1), (Some("cannot link mesh+pixel".into()), false));
        let (r2, rh2) = cached_in(&cache, &bkey, settings, b"bad-mesh", None, fail);
        assert_eq!((r2.err(), rh2), (Some("cannot link mesh+pixel".into()), true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn old_linked_build_folders_are_pruned_keeping_recent_and_current() {
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        let current = dir.path().join("0000000000000001");
        std::fs::create_dir_all(&current).unwrap();
        for (i, age_h) in [(2, 5), (3, 4), (4, 3), (5, 2)] {
            let p = dir.path().join(format!("{i:016x}"));
            std::fs::create_dir_all(&p).unwrap();
            let stamp = p.join(LAST_USED);
            std::fs::write(&stamp, b"").unwrap();
            let t = now - Duration::from_secs(age_h * 3600);
            std::fs::File::options()
                .write(true)
                .open(&stamp)
                .unwrap()
                .set_modified(t)
                .unwrap();
        }
        prune_at(dir.path(), &current, 3, now);
        assert!(current.exists());
        assert!(dir.path().join("0000000000000005").exists());
        assert!(dir.path().join("0000000000000004").exists());
        assert!(!dir.path().join("0000000000000003").exists());
        assert!(!dir.path().join("0000000000000002").exists());
    }

    #[test]
    fn concurrent_linked_misses_translate_once_via_singleflight() {
        use std::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::open(dir.path()).unwrap());
        let bkey = [0x99u8; 32];
        let settings = "opts=default;fit=true";
        let mesh: Arc<[u8]> = Arc::from(b"concurrent-mesh-bytes".as_slice());
        let ps: Arc<[u8]> = Arc::from(b"concurrent-ps-bytes".as_slice());
        let runs = Arc::new(AtomicU64::new(0));
        let start = Arc::new(Barrier::new(4));

        let expected = FittedMesh {
            passes: vec![sample_shader(HwStage::Ms, b"m0")],
            pixel: Some(sample_shader(HwStage::Ps, b"p0")),
            fit: Fitted::AsLinked,
        };

        let mut handles = Vec::new();
        for _ in 0..4 {
            let cache = Arc::clone(&cache);
            let mesh = Arc::clone(&mesh);
            let ps = Arc::clone(&ps);
            let runs = Arc::clone(&runs);
            let start = Arc::clone(&start);
            let exp_passes = expected.passes.clone();
            let exp_pixel = expected.pixel.clone();
            handles.push(std::thread::spawn(move || {
                start.wait();
                cached_in(&cache, &bkey, settings, &mesh, Some(&ps), || {
                    runs.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    Ok(FittedMesh {
                        passes: exp_passes.clone(),
                        pixel: exp_pixel.clone(),
                        fit: Fitted::AsLinked,
                    })
                })
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            runs.load(Ordering::Relaxed),
            1,
            "concurrent linked cache misses must translate exactly once"
        );
        for (res, _) in &results {
            assert_same(res.as_ref().unwrap(), &expected);
        }
        assert_eq!(results.iter().filter(|(_, hit)| !*hit).count(), 1);
        assert_eq!(results.iter().filter(|(_, hit)| *hit).count(), 3);
    }
}
