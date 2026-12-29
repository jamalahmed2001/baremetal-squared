//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! Native pipelines support vertex or mesh plus pixel streams and compute. The
//! inferred console graphics path still needs its raw mesh-stage registers decoded.
//! Tessellation, geometry and plain graphics descriptions keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    #[cfg(target_os = "macos")]
    digest: [u8; 32],
    /// The container's length, as logged once its bytes are gone.
    pub(crate) size: usize,
    /// Classified before prewarming can release the container.
    #[cfg(target_os = "macos")]
    builder: bool,
    /// A builder program of the copy shape (`native::bvh_copy_trace`).
    #[cfg(target_os = "macos")]
    builder_copy: bool,
    #[cfg(target_os = "macos")]
    ambient: Option<crate::native::ambient::Role>,
    /// Shared source container. Native graphics retains it for rectangle-list translation
    /// and mesh/pixel linking; other stages release it after translation.
    #[cfg(any(test, target_os = "macos"))]
    container: Mutex<Vec<u8>>,
    /// Its standalone translation for the native host.
    #[cfg(target_os = "macos")]
    native: std::sync::OnceLock<Result<Arc<baremetal_shader::emit::HostShader>, String>>,
    /// F16_PACKED-off retry; filled only on MSC refusal, never via the f16_packed=1 disk cache.
    #[cfg(target_os = "macos")]
    native_no_f16: std::sync::OnceLock<Result<Arc<baremetal_shader::emit::HostShader>, String>>,
    /// Converter-aware `atomic_locks: true` retry; filled only when MSC refuses `atomic*.i64`.
    #[cfg(target_os = "macos")]
    native_atomic_locks: std::sync::OnceLock<Result<Arc<baremetal_shader::emit::HostShader>, String>>,
    /// Its translation for rectangle lists (guessed vertex shaders; made at the first such draw).
    #[cfg(target_os = "macos")]
    rect: std::sync::OnceLock<Result<Arc<baremetal_shader::emit::HostShader>, String>>,
    /// Its translation for dispatches of thread counts (compute shaders; made at the first one).
    #[cfg(target_os = "macos")]
    threads: std::sync::OnceLock<Result<Arc<baremetal_shader::emit::HostShader>, String>>,
    /// Where the title last held the container when it made a pipeline of it (0: nowhere, the
    /// host put it together), to read it again for [`native_threads`].
    #[cfg(target_os = "macos")]
    at: std::sync::atomic::AtomicUsize,
    /// The prewarm pool put its translation in the disk cache without keeping it ([`prewarm`]):
    /// `native()` reads it there, without translating.
    #[cfg(target_os = "macos")]
    ahead: std::sync::atomic::AtomicBool,
    /// The prewarm pool keeps its translation: an earlier run bound it early, or a pipeline put
    /// off waits for it.
    #[cfg(target_os = "macos")]
    wanted: std::sync::atomic::AtomicBool,
}

/// Containers in memory now, by `[graphics count, graphics bytes, compute count, compute bytes]`
/// (`BAREMETAL_TRACE_MEMORY`).
#[cfg(target_os = "macos")]
static HELD: [std::sync::atomic::AtomicUsize; 4] = [const { std::sync::atomic::AtomicUsize::new(0) }; 4];

/// Containers read again when not in memory: `[disk, title memory, failed]`.
#[cfg(target_os = "macos")]
static READ_BACK: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

#[cfg(target_os = "macos")]
pub(crate) fn read_backs() -> [usize; 3] {
    std::array::from_fn(|i| READ_BACK[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// How many containers the shaders hold in memory, and their bytes, as `[graphics count, graphics bytes, compute count, compute bytes]`.
#[cfg(target_os = "macos")]
pub(crate) fn held_by_kind() -> [usize; 4] {
    std::array::from_fn(|i| HELD[i].load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(target_os = "macos")]
fn held_add(stage: &str, bytes: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let at = if stage == "compute" { 2 } else { 0 };
    HELD[at].fetch_add(1, Relaxed);
    HELD[at + 1].fetch_add(bytes, Relaxed);
}

#[cfg(target_os = "macos")]
fn held_sub(stage: &str, bytes: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let at = if stage == "compute" { 2 } else { 0 };
    HELD[at].fetch_sub(1, Relaxed);
    HELD[at + 1].fetch_sub(bytes, Relaxed);
}

#[cfg(target_os = "macos")]
impl Drop for Shader {
    fn drop(&mut self) {
        let held = self.container.get_mut().map_or_else(|e| e.into_inner().len(), |c| c.len());
        if held != 0 {
            held_sub(self.stage, held);
        }
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// A native container may contain multiple hardware programs. Keep the stream's selected
/// stage in the identity, so sharing a container cannot turn its mesh consumer into a pixel stage.
type ShaderKey = (&'static str, [u8; 32]);
static SHADERS: Mutex<Option<HashMap<ShaderKey, Arc<Shader>>>> = Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry((stage, *full.as_bytes()))
        .or_insert_with(|| {
            let s = Arc::new(Shader::new(stage, bytes));
            // Tests that read containers back would race the translation, which lets them go.
            #[cfg(target_os = "macos")]
            if !cfg!(test) || stage == "prewarm-test" {
                prewarm(&s);
            }
            s
        })
        .clone()
}

/// Translate `shader` ahead on a host worker, so the title's thread finds it done when it first
/// binds it: ~1,300 first binds at the first world frame would otherwise translate inline, tens
/// of seconds in all, past the title's own watchdog. `native()` is a `OnceLock`, so whoever gets
/// there first does the work. Translations the pool does not keep go only to the disk cache
/// ([`keeps_translation`]), where the first bind reads them. Shaders earlier runs bound go first
/// ([`crate::prewarm`]); the workers are all cores but two, below the title's threads.
/// `BAREMETAL_NO_SHADER_PREWARM=1` turns this off.
#[cfg(target_os = "macos")]
static QUEUE: crate::prewarm::Queue<Arc<Shader>> = crate::prewarm::Queue::new();

/// Puts `shader` at the front of the prewarm pool's work (a pipeline that was put off waits for it).
#[cfg(target_os = "macos")]
pub(crate) fn prewarm_next(shader: &Arc<Shader>) {
    shader.wanted.store(true, std::sync::atomic::Ordering::Relaxed);
    QUEUE.push(shader.clone(), true);
}

#[cfg(target_os = "macos")]
fn prewarm(shader: &Arc<Shader>) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static POOL: OnceLock<bool> = OnceLock::new();
    static QUEUED: AtomicUsize = AtomicUsize::new(0);
    static DONE: AtomicUsize = AtomicUsize::new(0);
    static DXIL: AtomicUsize = AtomicUsize::new(0);
    let on = *POOL.get_or_init(|| {
        if std::env::var_os("BAREMETAL_NO_SHADER_PREWARM").is_some_and(|v| !v.is_empty() && v != "0") {
            return false;
        }
        let cores = std::thread::available_parallelism().map_or(8, usize::from);
        // `BAREMETAL_PREWARM_WORKERS=<n>`: the pool's size instead of all cores but two.
        let n = std::env::var("BAREMETAL_PREWARM_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| crate::prewarm::pool_size(cores));
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("shader-prewarm-{i}")).spawn(|| {
                crate::prewarm::lower_priority();
                loop {
                    let s = QUEUE.pop();
                    let held = s.warm();
                    let dxil_mb = (DXIL.fetch_add(held, Relaxed) + held) >> 20;
                    let n = DONE.fetch_add(1, Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::info!("shaders prewarmed n={n} pending={} dxil_mb={dxil_mb}", QUEUED.load(Relaxed).saturating_sub(n));
                    }
                }
            });
        }
        let first = with_first_binds(|l| l.len());
        tracing::info!(threads = n, first_binds = first, "shader prewarm pool started");
        true
    });
    if on {
        QUEUED.fetch_add(1, Relaxed);
        let first = with_first_binds(|l| l.contains(&shader.hash));
        shader.wanted.store(first, Relaxed);
        QUEUE.push(shader.clone(), first);
    }
}

/// Whether the prewarm pool keeps a shader's translation in memory rather than only putting it
/// in the disk cache: when it is `wanted` ([`Shader::wanted`]), when there is no disk cache to
/// read it back from, and when every container is being dumped (`BAREMETAL_DUMP_ALL_SHADERS`,
/// which `native()` does). The game registers some 16,000 shaders and binds a fraction of them;
/// their DXIL, about 1 GiB, otherwise stays for the whole run.
#[cfg(any(test, target_os = "macos"))]
fn keeps_translation(wanted: bool, disk_cache: bool, dumping: bool) -> bool {
    wanted || !disk_cache || dumping
}

/// Inspect both archive DXIL/XDAT and the native host's ACCC/FSPX pieces, through
/// the same parser as translation. Malformed/unknown containers still get the usual refusal.
#[cfg(target_os = "macos")]
pub(crate) fn is_builder_container(bytes: &[u8]) -> bool {
    builder_container(bytes).0
}

/// Whether the container holds a BVH builder program, and one of the copy shape (#496). The
/// translator lists no root views for the builder, so the shape comes from the used descriptors.
#[cfg(target_os = "macos")]
fn builder_container(bytes: &[u8]) -> (bool, bool) {
    use crate::native::list::View;
    use baremetal_shader::{Container, FourCC, NativeProgram, ResourceType, RootType};
    let Ok(c) = Container::parse(bytes) else { return (false, false) };
    let Some(programs) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))
        .and_then(|part| baremetal_shader::native_programs(part.data).ok())
    else {
        return (false, false);
    };
    let copy = |p: &NativeProgram| {
        let kind = |k| match k { ResourceType::Srv => View::Srv, ResourceType::Uav => View::Uav, _ => View::Cbv };
        let used = p.used.iter().filter(|u| u.root == RootType::Descriptor);
        let views: Vec<(u8, View)> = used.map(|u| (u.slot, kind(u.kind))).collect();
        crate::native::bvh_copy_trace::is_copy_shape(&views)
    };
    let builder = programs.iter().any(NativeProgram::is_spilled);
    (builder, programs.iter().any(|p| p.is_spilled() && copy(p)))
}

/// The list of first binds ([`crate::prewarm::FirstBinds`]), read from the cache folder on first use.
#[cfg(target_os = "macos")]
static FIRST_BINDS: Mutex<Option<crate::prewarm::FirstBinds>> = Mutex::new(None);

#[cfg(target_os = "macos")]
fn with_first_binds<R>(f: impl FnOnce(&mut crate::prewarm::FirstBinds) -> R) -> R {
    let mut list = FIRST_BINDS.lock().unwrap_or_else(|e| e.into_inner());
    f(list.get_or_insert_with(|| {
        let text = crate::shader_cache::first_binds_file().and_then(|p| std::fs::read_to_string(p).ok());
        crate::prewarm::FirstBinds::parse(text.as_deref().unwrap_or(""))
    }))
}

/// Persists any trailing first-bind hashes not yet written by the periodic `WRITE_EVERY` batch.
#[cfg(target_os = "macos")]
pub fn flush_first_binds() {
    let Some(path) = crate::shader_cache::first_binds_file() else {
        return;
    };
    let text = FIRST_BINDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(crate::prewarm::FirstBinds::flush);
    if let Some(text) = text {
        crate::prewarm::write(path, &text);
    }
}

impl Shader {
    fn new(stage: &'static str, bytes: &[u8]) -> Shader {
        let digest = blake3::hash(bytes);
        let hash = digest.to_hex()[..16].to_owned();
        #[cfg(target_os = "macos")]
        let ambient = crate::native::ambient::role(stage, bytes, &hash);
        #[cfg(target_os = "macos")]
        let builder = if stage == "compute" { builder_container(bytes) } else { (false, false) };
        #[cfg(target_os = "macos")]
        held_add(stage, bytes.len());
        Shader {
            stage,
            hash,
            #[cfg(target_os = "macos")]
            digest: *digest.as_bytes(),
            size: bytes.len(),
            #[cfg(target_os = "macos")]
            builder: stage == "compute" && builder.0,
            #[cfg(target_os = "macos")]
            builder_copy: stage == "compute" && builder.1,
            #[cfg(target_os = "macos")]
            ambient,
            #[cfg(any(test, target_os = "macos"))]
            container: Mutex::new(bytes.to_vec()),
            #[cfg(target_os = "macos")]
            native: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            native_no_f16: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            native_atomic_locks: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            rect: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            threads: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            at: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(target_os = "macos")]
            ahead: std::sync::atomic::AtomicBool::new(false),
            #[cfg(target_os = "macos")]
            wanted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn for_test(stage: &'static str, bytes: &[u8]) -> Shader {
        Self::new(stage, bytes)
    }

    /// The translation for the native host, made on first use; the reason if there is none.
    #[cfg(target_os = "macos")]
    pub(crate) fn native(&self) -> Result<&Arc<baremetal_shader::emit::HostShader>, &str> {
        self.native
            .get_or_init(|| self.translate_native(crate::prewarm::kept_dir().as_deref()))
            .as_ref()
            .map_err(String::as_str)
    }
}

/// A mesh program linked to its pixel program for the native host ([`Shader::native_linked`]).
#[cfg(target_os = "macos")]
#[derive(Clone)]
pub(crate) struct Linked {
    /// The mesh program: one translation, or the passes it is drawn in to fit Metal's limit.
    pub passes: Vec<Arc<baremetal_shader::emit::HostShader>>,
    pub pixel: Option<Arc<baremetal_shader::emit::HostShader>>,
    pub fit: baremetal_shader::emit::Fitted,
}

/// What a linked translation is kept by: the content of the mesh and of the pixel container.
#[cfg(target_os = "macos")]
type LinkKey = ([u8; 32], Option<[u8; 32]>);

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn link_key(mesh: &[u8], pixel: Option<&[u8]>) -> LinkKey {
    (*blake3::hash(mesh).as_bytes(), pixel.map(|p| *blake3::hash(p).as_bytes()))
}

/// The mesh and pixel containers linked, the mesh program made to fit Metal's limit if `fit`.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn link(mesh: &[u8], pixel: Option<&[u8]>, fit: bool) -> Result<Linked, String> {
    let (mesh_options, pixel_options) = linked_options(pixel);
    link_fitted(mesh, pixel, fit, mesh_options, pixel_options).map(Linked::from_fitted)
}

#[cfg(target_os = "macos")]
fn link_fitted(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    fit: bool,
    mesh_options: baremetal_shader::emit::Options,
    pixel_options: baremetal_shader::emit::Options,
) -> Result<baremetal_shader::emit::FittedMesh, String> {
    use baremetal_shader::emit;
    let made = if fit {
        emit::translate_fitted_with(mesh, pixel, mesh_options, pixel_options)
    } else {
        emit::translate_linked_with(mesh, pixel, mesh_options, pixel_options).map(|(mesh, pixel)| {
            emit::FittedMesh {
                passes: vec![mesh],
                pixel,
                fit: emit::Fitted::AsLinked,
            }
        })
    };
    made.map_err(|e| e.to_string())
}

#[cfg(target_os = "macos")]
impl Linked {
    fn from_fitted(m: baremetal_shader::emit::FittedMesh) -> Self {
        Self {
            passes: m.passes.into_iter().map(Arc::new).collect(),
            pixel: m.pixel.map(Arc::new),
            fit: m.fit,
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn linked_options(
    pixel: Option<&[u8]>,
) -> (baremetal_shader::emit::Options, baremetal_shader::emit::Options) {
    let base = crate::native::shaders::options();
    let mesh_options = pixel.map_or(base, |pixel| {
        crate::native::rcp_fast::configure(pixel, crate::native::exposure::configure(pixel, base))
    });
    // `selective_isa` may enable `native_f16` on `HwStage::Ps` (`denylist_cs_ps`) while leaving
    // `HwStage::Ms` untouched, so apply it only to `pixel_options`.
    let pixel_options = pixel.map_or(mesh_options, |pixel| {
        crate::native::selective_isa::configure(pixel, mesh_options)
    });
    (mesh_options, pixel_options)
}

#[cfg(target_os = "macos")]
pub(crate) fn linked_settings(
    mesh_options: &baremetal_shader::emit::Options,
    pixel_options: &baremetal_shader::emit::Options,
    fit: bool,
) -> String {
    if mesh_options == pixel_options {
        format!("{pixel_options:?};fit={fit}")
    } else {
        format!("{pixel_options:?};mesh={mesh_options:?};fit={fit}")
    }
}

/// [`crate::native::shaders::link`]: whether the linked cache held `(mesh, pixel)` already, and
/// whether it links (`false` for a refusal, which is cached as well).
#[cfg(target_os = "macos")]
pub(crate) fn link_into_cache(mesh: &[u8], pixel: Option<&[u8]>) -> (bool, bool) {
    let (mesh_options, pixel_options) = linked_options(pixel);
    let fit = crate::native::shaders::mesh_fit();
    let settings = linked_settings(&mesh_options, &pixel_options, fit);
    let cached = crate::linked_cache::present(mesh, pixel, &settings);
    let made = crate::linked_cache::get_or_translate(mesh, pixel, &settings, || {
        link_fitted(mesh, pixel, fit, mesh_options, pixel_options)
    });
    (cached, made.is_ok())
}

/// Links `(mesh, pixel)` through [`crate::linked_cache`] with the live native options and fit policy.
#[cfg(target_os = "macos")]
pub(crate) fn link_cached(
    mesh: &[u8],
    pixel: Option<&[u8]>,
) -> Result<baremetal_shader::emit::FittedMesh, String> {
    let (mesh_options, pixel_options) = linked_options(pixel);
    let fit = crate::native::shaders::mesh_fit();
    let settings = linked_settings(&mesh_options, &pixel_options, fit);
    crate::linked_cache::get_or_translate(mesh, pixel, &settings, || {
        link_fitted(mesh, pixel, fit, mesh_options, pixel_options)
    })
}

/// Links `(mesh, pixel)` through [`crate::linked_cache`] with `atomic_locks: true` (own cache key).
#[cfg(target_os = "macos")]
pub(crate) fn link_cached_with_atomic_locks(
    mesh: &[u8],
    pixel: Option<&[u8]>,
) -> Result<baremetal_shader::emit::FittedMesh, String> {
    let (mesh_base, pixel_base) = linked_options(pixel);
    let mesh_options = baremetal_shader::emit::Options {
        atomic_locks: true,
        ..mesh_base
    };
    let pixel_options = baremetal_shader::emit::Options {
        atomic_locks: true,
        ..pixel_base
    };
    let fit = crate::native::shaders::mesh_fit();
    let settings = linked_settings(&mesh_options, &pixel_options, fit);
    crate::linked_cache::get_or_translate(mesh, pixel, &settings, || {
        link_fitted(mesh, pixel, fit, mesh_options, pixel_options)
    })
}

/// Links `(mesh, pixel)` with `F16_PACKED` forced off using the live `(mesh_options, pixel_options)`,
/// bypassing the `f16_packed=1` disk cache.
#[cfg(target_os = "macos")]
pub(crate) fn link_no_f16_packed(
    mesh: &[u8],
    pixel: Option<&[u8]>,
) -> Result<baremetal_shader::emit::FittedMesh, String> {
    let (mesh_options, pixel_options) = linked_options(pixel);
    let fit = crate::native::shaders::mesh_fit();
    baremetal_shader::emit::with_f16_packed_disabled(|| {
        #[cfg(test)]
        assert!(
            !baremetal_shader::emit::f16_packed_enabled(),
            "link_no_f16_packed must link with F16_PACKED forced off"
        );
        link_fitted(mesh, pixel, fit, mesh_options, pixel_options)
    })
}

#[cfg(target_os = "macos")]
type LinkedMap =Mutex<HashMap<LinkKey, Arc<OnceLock<Result<Linked, String>>>>>;

#[cfg(target_os = "macos")]
fn linked_slots() -> &'static LinkedMap {
    static SLOTS: OnceLock<LinkedMap> = OnceLock::new();
    SLOTS.get_or_init(Default::default)
}

/// In-memory cache for [`Shader::native_linked_with_atomic_locks`] (backed by disk `linked_cache`).
#[cfg(target_os = "macos")]
fn linked_atomic_locks_slots() -> &'static LinkedMap {
    static SLOTS: OnceLock<LinkedMap> = OnceLock::new();
    SLOTS.get_or_init(Default::default)
}

/// In-memory cache for [`Shader::native_linked_no_f16_packed`] (not [`linked_slots`] / disk).
#[cfg(target_os = "macos")]
fn linked_no_f16_slots() -> &'static LinkedMap {
    static SLOTS: OnceLock<LinkedMap> = OnceLock::new();
    SLOTS.get_or_init(Default::default)
}

#[cfg(target_os = "macos")]
impl Shader {
    fn linked_key(&self, pixel: Option<&Shader>) -> LinkKey {
        (self.digest, pixel.map(|shader| shader.digest))
    }

    /// A linked result already in memory, including a cached refusal.
    fn linked_in_memory(&self, pixel: Option<&Shader>) -> bool {
        linked_slots()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&self.linked_key(pixel))
            .is_some_and(|slot| slot.get().is_some())
    }

    /// Whether [`Self::native_linked`] already has the result in memory or on disk.
    pub(crate) fn linked_ready(&self, pixel: Option<&Shader>) -> bool {
        if self.linked_in_memory(pixel) {
            return true;
        }
        let Ok(mesh) = self.container_again() else { return false };
        let ps = match pixel.map(Shader::container_again).transpose() {
            Ok(ps) => ps,
            Err(_) => return false,
        };
        let (mesh_options, pixel_options) = linked_options(ps.as_deref());
        let settings = linked_settings(&mesh_options, &pixel_options, crate::native::shaders::mesh_fit());
        crate::linked_cache::present(&mesh, ps.as_deref(), &settings)
    }

    /// Link before conversion, with the native page-table layout and wave32 host options, and
    /// make the mesh program fit Metal's mesh output limit (`translate_fitted`; with
    /// `BAREMETAL_MESH_FIT=0` it is left as linked). Kept in memory per `(mesh, pixel)` pair and
    /// persisted on disk through [`crate::linked_cache`].
    pub(crate) fn native_linked(&self, pixel: Option<&Shader>) -> Result<Linked, String> {
        let key = self.linked_key(pixel);
        let slot = Arc::clone(
            linked_slots()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new())),
        );
        slot.get_or_init(|| {
            let mesh = self.container_again()?;
            let ps = pixel.map(Shader::container_again).transpose()?;
            let (mesh_options, pixel_options) = linked_options(ps.as_deref());
            let fit = crate::native::shaders::mesh_fit();
            let settings = linked_settings(&mesh_options, &pixel_options, fit);
            crate::native::shaders::keep(&mesh);
            if let Some(ps_bytes) = ps.as_deref() {
                crate::native::shaders::keep(ps_bytes);
            }
            crate::native::shaders::keep_pair(&mesh, ps.as_deref());
            let fitted = crate::linked_cache::get_or_translate(&mesh, ps.as_deref(), &settings, || {
                link_fitted(&mesh, ps.as_deref(), fit, mesh_options, pixel_options)
            })?;
            let linked = Linked::from_fitted(fitted);
            use baremetal_shader::emit::Fitted;
            match linked.fit {
                Fitted::AsLinked => {}
                Fitted::Reordered { from, bytes } => tracing::info!(
                    mesh = %self.hash, pixel = pixel.map_or("-", |p| &p.hash), from, bytes,
                    "mesh outputs over Metal's limit: declared in a tighter order"
                ),
                Fitted::Split { from, excluded, bytes } => tracing::info!(
                    mesh = %self.hash, pixel = pixel.map_or("-", |p| &p.hash), from, bytes, excluded, passes = linked.passes.len(),
                    "mesh outputs over Metal's limit: reordered and drawn in passes"
                ),
                Fitted::TooLarge { from, bytes } => tracing::warn!(
                    mesh = %self.hash, pixel = pixel.map_or("-", |p| &p.hash), from, bytes,
                    "mesh outputs over Metal's limit: too large even for passes"
                ),
            }
            Ok(linked)
        })
        .clone()
    }

    /// Whether [`Self::native_linked_with_atomic_locks`] is already in memory.
    pub(crate) fn linked_atomic_locks_in_memory(&self, pixel: Option<&Shader>) -> bool {
        linked_atomic_locks_slots()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&self.linked_key(pixel))
            .is_some_and(|slot| slot.get().is_some())
    }

    /// Whether [`Self::native_linked_with_atomic_locks`] already has the result in memory or on disk.
    pub(crate) fn linked_atomic_locks_ready(&self, pixel: Option<&Shader>) -> bool {
        if self.linked_atomic_locks_in_memory(pixel) {
            return true;
        }
        let Ok(mesh) = self.container_again() else { return false };
        let ps = match pixel.map(Shader::container_again).transpose() {
            Ok(ps) => ps,
            Err(_) => return false,
        };
        let (mesh_base, pixel_base) = linked_options(ps.as_deref());
        let mesh_options = baremetal_shader::emit::Options {
            atomic_locks: true,
            ..mesh_base
        };
        let pixel_options = baremetal_shader::emit::Options {
            atomic_locks: true,
            ..pixel_base
        };
        let settings = linked_settings(&mesh_options, &pixel_options, crate::native::shaders::mesh_fit());
        crate::linked_cache::present(&mesh, ps.as_deref(), &settings)
    }

    /// Link with `atomic_locks: true`, persisted through [`crate::linked_cache`] under its own key.
    pub(crate) fn native_linked_with_atomic_locks(&self, pixel: Option<&Shader>) -> Result<Linked, String> {
        let key = self.linked_key(pixel);
        let slot = Arc::clone(
            linked_atomic_locks_slots()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new())),
        );
        slot.get_or_init(|| {
            let mesh = self.container_again()?;
            let ps = pixel.map(Shader::container_again).transpose()?;
            let fitted = link_cached_with_atomic_locks(&mesh, ps.as_deref())?;
            Ok(Linked::from_fitted(fitted))
        })
        .clone()
    }

    /// Link with F16_PACKED off; cached in [`linked_no_f16_slots`], never the f16_packed=1 disk cache.
    pub(crate) fn native_linked_no_f16_packed(&self, pixel: Option<&Shader>) -> Result<Linked, String> {
        let key = self.linked_key(pixel);
        let slot = Arc::clone(
            linked_no_f16_slots()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new())),
        );
        slot.get_or_init(|| {
            let mesh = self.container_again()?;
            let ps = pixel.map(Shader::container_again).transpose()?;
            let fitted = link_no_f16_packed(&mesh, ps.as_deref())?;
            Ok(Linked::from_fitted(fitted))
        })
        .clone()
    }

    /// Whether the translation for the native host is made (or refused) already, or in the disk
    /// cache, where `native()` reads it without translating.
    pub(crate) fn native_ready(&self) -> bool {
        self.native.get().is_some() || self.ahead.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether [`Self::native`] is already populated in memory (including a cached refusal).
    pub(crate) fn native_in_memory(&self) -> bool {
        self.native.get().is_some()
    }

    /// The prewarm pool's work on this shader: its translation made, and kept
    /// ([`keeps_translation`]) or only put in the disk cache. Returns the DXIL bytes kept.
    fn warm(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let dumping = baremetal_core::switch_on!(baremetal_core::switches::DUMP_ALL_SHADERS);
        if self.native.get().is_some() || keeps_translation(self.wanted.load(Relaxed), true, dumping) {
            return self.native().map_or(0, |h| h.dxil.len());
        }
        let container = self.container.lock().unwrap_or_else(|e| e.into_inner());
        if self.native.get().is_some() || container.is_empty() {
            return 0;
        }
        crate::native::shaders::keep(&container);
        if crate::native::shaders::cached(&container) {
            drop(container);
            self.release_if_kept(crate::prewarm::kept_dir().as_deref());
            self.ahead.store(true, Relaxed);
            return 0;
        }
        // Into the disk cache (a refusal too), where `native()` reads it.
        let made = crate::native::shaders::translate(&container);
        if keeps_translation(false, crate::native::shaders::cached(&container), false) {
            // No disk cache: keep what was made, as `native()` would have.
            drop(container);
            let held = made.as_ref().map_or(0, |h| h.dxil.len());
            let _ = self.native.set(made.map(Arc::new));
            return held;
        }
        drop(container);
        self.release_if_kept(crate::prewarm::kept_dir().as_deref());
        self.ahead.store(true, Relaxed);
        0
    }

    /// Whether the rectangle-list translation is made (or refused) already.
    pub(crate) fn rect_ready(&self) -> bool {
        self.rect.get().is_some()
    }

    /// Whether the thread-count dispatch translation is made (or refused) already.
    pub(crate) fn threads_ready(&self) -> bool {
        self.threads.get().is_some()
    }

    /// The translation for dispatches of thread counts (`Options::thread_counts`), made on first use.
    pub(crate) fn native_threads_shader(&self) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        self.threads
            .get_or_init(|| {
                self.native()?;
                crate::native::shaders::translate_threads(&self.container_again()?).map(Arc::new)
            })
            .clone()
    }

    /// The translation itself. The container may be gone already (the prewarm lets go of what it
    /// has put in the disk cache), so it comes from [`Self::container_from`].
    #[cfg(target_os = "macos")]
    fn translate_native(&self, kept: Option<&std::path::Path>) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let container = self.container_from(kept)?;
        // For `baremetal translate --cache`, once the translator has changed.
        crate::native::shaders::keep(&container);
        let made = crate::native::shaders::translate(&container).map(Arc::new);
        if (made.is_err() || std::env::var_os("BAREMETAL_DUMP_ALL_SHADERS").is_some())
            && let Some(dir) = std::env::var_os("BAREMETAL_DUMP_REFUSED")
        {
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{}_{}.bin", self.stage, self.hash)), &container);
        }
        // A graphics container is read again (rectangle lists, linking, variants): it goes once
        // it is on disk. A compute container is read again from the title.
        if matches!(self.stage, "vertex" | "mesh" | "pixel") {
            self.release_if_kept(kept);
        } else {
            let mut held = self.container.lock().unwrap_or_else(|e| e.into_inner());
            if !held.is_empty() {
                held_sub(self.stage, held.len());
                *held = Vec::new();
            }
        }
        made
    }

    /// Lets the container go if the kept-containers folder `kept` holds it, so that
    /// [`Self::container_from`] can read it from there.
    #[cfg(target_os = "macos")]
    fn release_if_kept(&self, kept: Option<&std::path::Path>) {
        if kept.is_some_and(|d| d.join(&self.hash).is_file()) {
            let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
            if !container.is_empty() {
                held_sub(self.stage, container.len());
                *container = Vec::new();
            }
        }
    }

    /// The container, from memory, else from the kept-containers folder `kept` (checked against
    /// its hash), else from where the title held it.
    fn container_from(&self, kept: Option<&std::path::Path>) -> Result<Vec<u8>, String> {
        let held = self.container.lock().unwrap_or_else(|e| e.into_inner());
        if !held.is_empty() {
            return Ok(held.clone());
        }
        drop(held);
        if let Some(bytes) = kept.and_then(|d| crate::prewarm::read_kept(&d.join(&self.hash))) {
            READ_BACK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(bytes);
        }
        let again = self.title_container();
        READ_BACK[if again.is_ok() { 1 } else { 2 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        again
    }

    /// The container read again from where the title held it.
    fn title_container(&self) -> Result<Vec<u8>, String> {
        let mut container = vec![0; self.size];
        let at = self.at.load(std::sync::atomic::Ordering::Relaxed);
        if at == 0 || !crate::queue::read_bytes(at, &mut container) {
            return Err("its container is no longer in title memory".into());
        }
        if blake3::hash(&container).to_hex()[..16] != *self.hash {
            return Err("its container changed since the pipeline was made".into());
        }
        Ok(container)
    }

    /// The container: kept in memory, read from the kept-containers folder, or read again from
    /// where the title held it (a compute shader's is let go once translated).
    fn container_again(&self) -> Result<Vec<u8>, String> {
        self.container_from(crate::prewarm::kept_dir().as_deref())
    }

    /// A pixel shader's translation for integer colour targets (`Options::integer_targets`);
    /// not kept here (the disk cache and the pipeline caches keep it). Made from the kept
    /// container, so it does not need the title to hold the container still (pixel containers
    /// cost ~110 MB of host memory).
    pub(crate) fn translate_targets(&self, integer: u8) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let kept = crate::prewarm::kept_dir();
        let container = self.container_from(kept.as_deref())?;
        crate::native::shaders::keep(&container);
        let made = crate::native::shaders::translate_targets(&container, integer).map(Arc::new);
        self.release_if_kept(kept.as_deref());
        made
    }

    /// Host translation with F16_PACKED forced off; cached in `native_no_f16`, bypasses disk cache.
    pub(crate) fn native_no_f16_packed(&self) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        self.native_no_f16
            .get_or_init(|| {
                let bytes = self.container_again()?;
                crate::native::shaders::translate_no_f16_packed(&bytes).map(Arc::new)
            })
            .clone()
    }

    /// Integer-target translation with F16_PACKED off; direct `translate_with`, no disk cache.
    pub(crate) fn translate_targets_no_f16_packed(
        &self,
        integer: u8,
    ) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let bytes = self.container_again()?;
        crate::native::shaders::translate_targets_no_f16_packed(&bytes, integer).map(Arc::new)
    }

    /// Whether [`Self::native_with_atomic_locks`] is already populated in memory.
    pub(crate) fn atomic_locks_ready(&self) -> bool {
        self.native_atomic_locks.get().is_some()
    }

    /// Whether [`Self::native_with_atomic_locks`] would find its translation on disk.
    pub(crate) fn atomic_locks_cached(&self) -> bool {
        self.container_again().is_ok_and(|c| crate::native::shaders::atomic_locks_cached(&c))
    }

    /// Converter-aware `atomic_locks: true` translation (ROV for own-pixel PS, lock words otherwise);
    /// disk-cached under its own `Options` key and memoized in `native_atomic_locks`.
    pub(crate) fn native_with_atomic_locks(&self) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        self.native_atomic_locks
            .get_or_init(|| {
                let bytes = self.container_again()?;
                crate::native::shaders::translate_with_atomic_locks(&bytes).map(Arc::new)
            })
            .clone()
    }

    /// Rectangle-list vertex translation with `atomic_locks: true` (own disk-cache key).
    pub(crate) fn translate_rect_with_atomic_locks(&self) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let bytes = self.container_again()?;
        crate::native::shaders::translate_rect_with_atomic_locks(&bytes).map(Arc::new)
    }

    /// Whether [`Self::translate_rect_with_atomic_locks`] would find its translation on disk.
    pub(crate) fn rect_atomic_locks_cached(&self) -> bool {
        self.container_again().is_ok_and(|c| crate::native::shaders::rect_atomic_locks_cached(&c))
    }

    /// Integer-target pixel translation with `atomic_locks: true` (own disk-cache key).
    pub(crate) fn translate_targets_with_atomic_locks(
        &self,
        integer: u8,
    ) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let bytes = self.container_again()?;
        crate::native::shaders::translate_targets_with_atomic_locks(&bytes, integer).map(Arc::new)
    }

    /// Whether [`Self::translate_targets_with_atomic_locks`] would find its translation on disk.
    pub(crate) fn targets_atomic_locks_cached(&self, integer: u8) -> bool {
        self.container_again()
            .is_ok_and(|c| crate::native::shaders::targets_atomic_locks_cached(&c, integer))
    }

    /// Thread-count compute translation with `atomic_locks: true` (own disk-cache key).
    pub(crate) fn translate_threads_with_atomic_locks(
        &self,
    ) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        let bytes = self.container_again()?;
        crate::native::shaders::translate_threads_with_atomic_locks(&bytes).map(Arc::new)
    }

    /// Whether [`Self::translate_targets`] would find its translation on disk.
    pub(crate) fn targets_cached(&self, integer: u8) -> bool {
        self.container_again().is_ok_and(|c| crate::native::shaders::targets_cached(&c, integer))
    }

    /// Whether [`Self::translate_extra`] would find its translation on disk.
    pub(crate) fn extra_cached(&self, rect: bool, extra: u32, copy: [u8; 32], reads: Option<(u32, u64)>) -> bool {
        self.container_again().is_ok_and(|c| crate::native::shaders::extra_cached(&c, rect, extra, copy, reads))
    }

    /// A translation that also writes the `TEXCOORD` parameters in `extra` (not cached).
    pub(crate) fn translate_extra(&self, rect: bool, extra: u32, copy: [u8; 32], reads: Option<(u32, u64)>) -> Result<Arc<baremetal_shader::emit::HostShader>, String> {
        crate::native::shaders::translate_extra(&self.container_again()?, rect, extra, copy, reads).map(Arc::new)
    }

    /// The translation for rectangle-list draws, made on first use.
    pub(crate) fn native_rect(&self) -> Result<&Arc<baremetal_shader::emit::HostShader>, &str> {
        self.rect
            .get_or_init(|| {
                crate::native::shaders::translate_rect(&self.container_again()?).map(Arc::new)
            })
            .as_ref()
            .map_err(String::as_str)
    }
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    #[cfg(target_os = "macos")]
    builder: bool,
    #[cfg(target_os = "macos")]
    builder_copy: bool,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// Its graphics state, for the native host (streams only).
    #[cfg(target_os = "macos")]
    graphics: Option<Box<crate::native::state::Graphics>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Whether this pipeline is one of the title's ray-tracing structure builder stages.
#[cfg(target_os = "macos")]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether this pipeline is a builder program of the copy shape (`native::bvh_copy_trace`).
#[cfg(target_os = "macos")]
pub(crate) fn is_builder_copy(this: This) -> bool {
    !this.is_null() && pipeline(this).builder_copy
}

#[cfg(target_os = "macos")]
pub(crate) fn ambient_role(this: This) -> Option<crate::native::ambient::Role> {
    if this.is_null() {
        return None;
    }
    pipeline(this).shaders.iter().find_map(|shader| shader.ambient)
}

/// Zero-alloc check for whether title pipeline `this` contains any shader hash in `hashes`.
#[cfg(target_os = "macos")]
pub(crate) fn has_any_hash(this: This, hashes: &[String]) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| hashes.contains(&s.hash))
}

/// A title pipeline's stages (name, shader) and graphics state, for the native host.
#[cfg(target_os = "macos")]
pub(crate) fn native_stages(
    this: This,
) -> Option<(Vec<(&'static str, Arc<Shader>)>, Option<crate::native::state::Graphics>)> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let stages = p.shaders.iter().map(|s| (s.stage, s.clone())).collect();
    Some((stages, p.graphics.as_deref().cloned()))
}

/// Off-lock shader work needed before a mesh dispatch acquires `TITLE`: either linking a
/// described `(mesh, optional pixel)` pair or translating the cold `vertex`/`pixel` stages of a
/// guessed mesh pipeline.
#[cfg(target_os = "macos")]
pub(crate) enum ColdMeshStages {
    Link(Arc<Shader>, Option<Arc<Shader>>),
    Translate(Vec<Arc<Shader>>),
}

/// The owned stages of a described or guessed mesh pipeline that still need off-lock preparation.
#[cfg(target_os = "macos")]
pub(crate) fn cold_mesh_stages(this: This) -> Option<ColdMeshStages> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let graphics = p.graphics.as_ref()?;
    if let Some(mesh) = p.shaders.iter().find(|stage| stage.stage == "mesh") {
        if p.shaders.iter().any(|stage| !matches!(stage.stage, "mesh" | "pixel")) {
            return None;
        }
        let pixel = p.shaders.iter().find(|stage| stage.stage == "pixel");
        return (!mesh.linked_in_memory(pixel.map(Arc::as_ref)))
            .then(|| ColdMeshStages::Link(mesh.clone(), pixel.cloned()));
    }
    if graphics.is_guessed() {
        let cold: Vec<Arc<Shader>> = p
            .shaders
            .iter()
            .filter(|stage| matches!(stage.stage, "vertex" | "pixel") && !stage.native_in_memory())
            .cloned()
            .collect();
        if !cold.is_empty() {
            return Some(ColdMeshStages::Translate(cold));
        }
    }
    None
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn cold_mesh_stages_detects_guessed_vertex_and_pixel_stages() {
    let vs = Arc::new(Shader::for_test("vertex", b"off-lock guessed mesh vertex, non-container"));
    let ps = Arc::new(Shader::for_test("pixel", b"off-lock guessed mesh pixel, non-container"));
    let pipe = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders: vec![vs.clone(), ps.clone()],
        builder: false,
        builder_copy: false,
        bound: std::sync::atomic::AtomicBool::new(false),
        graphics: Some(Box::new(crate::native::state::Graphics::guess_base())),
    });
    let ptr = (&*pipe as *const Pipeline).cast::<Object>();
    let Some(ColdMeshStages::Translate(cold)) = cold_mesh_stages(ptr) else {
        panic!("expected cold vertex+pixel stages for guessed mesh pipeline");
    };
    assert_eq!(cold.len(), 2);
    for shader in cold {
        let _ = shader.native();
    }
    assert!(cold_mesh_stages(ptr).is_none(), "warmed stages must not repeat off-lock translation");
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn failed_mesh_link_is_ready_only_for_the_same_stage_pair() {
    let mesh = Shader::for_test("mesh", b"off-lock mesh cache test, non-container");
    let pixel = Shader::for_test("pixel", b"off-lock mesh cache test, pixel");
    let other = Shader::for_test("pixel", b"off-lock mesh cache test, other pixel");
    assert!(!mesh.linked_in_memory(Some(&pixel)));
    assert!(mesh.native_linked(Some(&pixel)).is_err());
    assert!(mesh.linked_in_memory(Some(&pixel)));
    assert!(!mesh.linked_in_memory(Some(&other)));
    assert!(!mesh.linked_in_memory(None));
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    #[cfg(target_os = "macos")]
    if baremetal_core::switch_on!(baremetal_core::switches::TRACE_BIND) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static BINDS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
        let n = BINDS[usize::from(p.graphics.is_some())].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(with_state = p.graphics.is_some(), binds = n, "pipeline binds so far");
        }
    }
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    #[cfg(target_os = "macos")]
    if baremetal_core::switch_on!(baremetal_core::switches::TRACE_BIND) {
        tracing::info!(pipeline = ?this, frame, with_state = p.graphics.is_some(), shaders = p.shaders.len(), "bound for the first time");
    }
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.size, hash = %shader.hash, "first bind");
    }
    // For the next run's prewarm: these first.
    #[cfg(target_os = "macos")]
    if let Some(path) = crate::shader_cache::first_binds_file() {
        let due = with_first_binds(|l| {
            let mut urgent = false;
            for shader in &p.shaders {
                if l.add(&shader.hash) && first_bind_flush_urgent(shader.stage, shader.size) {
                    urgent = true;
                }
            }
            // Large first-sight compute must not wait for WRITE_EVERY=64 (thinned manifest gap).
            if urgent {
                l.flush()
            } else {
                l.due()
            }
        });
        if let Some(text) = due {
            crate::prewarm::write(path, &text);
        }
    }
}

/// Flush any non-empty compute first-bind at once: WRITE_EVERY=64 thinned the manifest so a
/// later archive replace / warm prewarm never saw kernels this run had already paid for.
/// (Large ≥64 KiB computes cold-compile for seconds — live 144734: 166–170 KiB — and were the
/// original urgent case; small computes hit the same thinned-write hole.)
#[cfg(target_os = "macos")]
fn first_bind_flush_urgent(stage: &str, size: usize) -> bool {
    stage == "compute" && size > 0
}

/// Shader hashes as printed in the pipeline diagnostics.
/// The `BAREMETAL_SKIP_PIPELINES` list: lower-case 16-digit shader hashes, others warned about and
/// left out (the D3D12 path and the native host read it alike).
#[cfg(target_os = "macos")]
pub(crate) fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "BAREMETAL_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    // SAFETY: the title passes `size` bytes of shader code.
    let shader = code_of(code).map(|bytes| shader(stage, unsafe { &*bytes }))?;
    #[cfg(target_os = "macos")]
    shader.at.store(code.code as usize, std::sync::atomic::Ordering::Relaxed);
    Some(shader)
}

/// The compute stage's shared [`Shader`] on title compute pipeline `this`, if any.
#[cfg(target_os = "macos")]
pub(crate) fn compute_shader(this: This) -> Option<Arc<Shader>> {
    if this.is_null() {
        return None;
    }
    let [shader] = &pipeline(this).shaders[..] else {
        return None;
    };
    Some(shader.clone())
}

/// Compute pipeline `this`'s shader hash (as logged) and its translation for dispatches of thread
/// counts (`Options::thread_counts`), made at the first one. The first translation let the
/// container go, so it is read again where the title held it, and used only if it still hashes
/// to the shader; if it is gone or changed, there is no translation.
// shortcut: a container the host put together (a compute pipeline of pieces, 0x218) has none;
// keep the pieces' addresses if one is ever dispatched with thread counts.
#[cfg(target_os = "macos")]
pub(crate) fn native_threads(this: This) -> (String, Result<Arc<baremetal_shader::emit::HostShader>, String>) {
    if this.is_null() {
        return (String::new(), Err("no pipeline".into()));
    }
    let Some(shader) = compute_shader(this) else {
        return (String::new(), Err("not a compute pipeline".into()));
    };
    let made = shader.native_threads_shader();
    (shader.hash.clone(), made)
}

/// The bytes a stage's bytecode names, if any.
fn code_of(code: &Bytecode) -> Option<*const [u8]> {
    (!code.code.is_null() && code.size != 0)
        .then(|| std::ptr::slice_from_raw_parts(code.code, code.size))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(target_os = "macos")] graphics: Option<Box<crate::native::state::Graphics>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(target_os = "macos")]
        graphics,
        #[cfg(target_os = "macos")]
        builder: matches!(shaders.as_slice(), [shader] if shader.builder),
        #[cfg(target_os = "macos")]
        builder_copy: matches!(shaders.as_slice(), [shader] if shader.builder_copy),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// A new pipeline with `base`'s shaders and `graphics` (device method 0x1b8, see
/// `native::console_state`).
#[cfg(target_os = "macos")]
pub(crate) fn derive(
    base: This,
    graphics: impl FnOnce(Option<&crate::native::state::Graphics>) -> crate::native::state::Graphics,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if base.is_null() {
        return E_INVALIDARG;
    }
    let from = pipeline(base);
    let shaders = from.shaders.clone();
    let graphics = graphics(from.graphics.as_deref());
    hand_out(shaders, Some(Box::new(graphics)), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(target_os = "macos")]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(target_os = "macos")]
        None,
        iid,
        out,
    )
}

/// Whether the console pipeline methods (0x1b8, 0x1c8, 0x218) are answered. They take hardware
/// code without stage descriptions, so the native host has to guess graphics stages (a mesh
/// producer is read as a vertex shader and refused). `BAREMETAL_CONSOLE_PIPELINES=0` answers
/// `E_NOTIMPL` instead, as the D3D12 host does: the title then falls back to stream pipelines
/// (0x2b0), whose containers describe every stage.
pub(crate) fn console_pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_CONSOLE_PIPELINES").is_none_or(|v| v != "0"))
}

/// `BAREMETAL_CONSOLE_COMPUTE=1`: answer device method 0x218 (a compute pipeline from a console
/// description) even with `BAREMETAL_CONSOLE_PIPELINES=0`. Compute pipelines carry all their
/// pieces, so there is nothing to guess; without them the title takes a lighting path with no
/// screen-probe tracing (#54, #1). Graphics stay on stream pipelines.
pub(crate) fn console_compute() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| console_pipelines() || baremetal_core::env_on("BAREMETAL_CONSOLE_COMPUTE"))
}

/// Device methods 0x1c8 and 0x218, the GDK reference's DeserializeGraphicsPipelineStateX and
/// DeserializeComputePipelineStateX (`(desc, iid, out)`, the pipeline state's IID;
/// title+0x2477578 and +0x24800d5): a pipeline from the pieces a serialized one was made of.
/// The graphics description, by the reference: the root signature (+0), then (pointer, size)
/// pairs from +8: 0 the packet (the register image), 1 its metadata, then code and metadata of
/// each hardware stage: 2/3 PS, 4/5 VS, 6/7 GS (where GFX10 runs vertex work as NGG), 8/9 ES,
/// 10/11 HS, 12/13 LS, 14/15 FS (0x108 bytes in all). With graphics inference enabled on macOS,
/// the pieces of PS and VS or GS are read.
/// shortcut: ES, HS, LS and FS are not read, so a tessellated pipeline is drawn without its
/// hull and domain work; outside the inferred path the pipeline has no shaders.
pub(crate) extern "system" fn create_unread_1c8(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !console_pipelines() {
        return object::E_NOTIMPL;
    }
    if !desc.is_null() && crate::kit::on() {
        // SAFETY: the title passes a description of this layout: 16 (pointer, size) pairs from +8.
        let pairs: [(usize, usize); 16] = std::array::from_fn(|i| unsafe {
            (desc.add(8 + 16 * i).cast::<usize>().read_unaligned(), desc.add(16 + 16 * i).cast::<usize>().read_unaligned())
        });
        let unread = unread_stages(&pairs);
        if !unread.is_empty() {
            crate::kit::note("graphics stages not read:", || unread.join(" "));
        }
    }
    // `BAREMETAL_GUESS_GRAPHICS=1`: a pipeline from the pieces of the first slot, with the
    // inferred state of `baremetal_shader::emit::graphics` and `native::state::Graphics::guessed`.
    #[cfg(target_os = "macos")]
    if !desc.is_null() && std::env::var_os("BAREMETAL_GUESS_GRAPHICS").is_some() {
        // The root signature at +0: its flags place the heaps the programs index (#11).
        // SAFETY: the title passes a description of this layout.
        let root = crate::root::blob_of(unsafe { desc.cast::<This>().read_unaligned() });
        // SAFETY: as above.
        match unsafe { graphics_containers(root.as_deref(), desc.add(8)) } {
            Ok(stages) => {
                // Pair 0 of the slot is its register image (pointer, size).
                // SAFETY: the title passes a description of this layout, and the image's bytes.
                let image: Vec<u32> = unsafe {
                    let (ptr, size) = (desc.add(8).cast::<usize>().read_unaligned(), desc.add(16).cast::<usize>().read_unaligned());
                    if ptr == 0 || size > 0x1000 {
                        Vec::new()
                    } else {
                        let bytes = std::slice::from_raw_parts(ptr as *const u8, size);
                        if let Some(dir) = std::env::var_os("BAREMETAL_DUMP_DESC_DIR") {
                            let names: Vec<&str> = stages.iter().map(|s| &s.hash[..8]).collect();
                            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("regs_{}_{ptr:x}.bin", names.join("_"))), bytes);
                        }
                        bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
                    }
                };
                return hand_out(
                    stages,
                    Some(Box::new(crate::native::state::Graphics::guess_from(&image))),
                    iid,
                    out,
                );
            }
            Err(reason) => {
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                    // SAFETY: a debugging read of the title's description.
                    let words: Vec<String> = (1..17).map(|i| format!("{:x}", unsafe { desc.cast::<u64>().add(i).read_unaligned() })).collect();
                    tracing::info!(?words, reason, "a graphics description whose shader pieces could not be inferred");
                }
            }
        }
    }
    create_unread_at(0x1c8, desc, iid, out)
}

/// The stages of a graphics description's (pointer, size) pairs that have pieces we never read:
/// ES (pairs 8/9), HS (10/11), LS (12/13) and FS (14/15). HS or LS means a tessellated pipeline,
/// drawn without its hull and domain work.
pub(crate) fn unread_stages(pairs: &[(usize, usize); 16]) -> Vec<&'static str> {
    [(8, "ES"), (10, "HS"), (12, "LS"), (14, "FS")]
        .into_iter()
        .filter(|&(pair, _)| pairs[pair] != (0, 0) || pairs[pair + 1] != (0, 0))
        .map(|(_, name)| name)
        .collect()
}

/// The vertex and pixel shader containers of a graphics description's pairs at `slot` (pairs
/// 4/5 VS or 6/7 GS, and 2/3 PS: code and metadata; see [`create_unread_1c8`]) as guessed
/// pipelines have them, each with the blob of the pipeline's root signature `root` if there is
/// one ([`baremetal_shader::emit::graphics::container_with_root`]). An empty stage list is a
/// slot without a vertex piece.
///
/// # Safety
/// `slot` points at a slot of eight (pointer, size) pairs.
#[cfg(target_os = "macos")]
unsafe fn graphics_containers(root: Option<&[u8]>, slot: *const u8) -> Result<Vec<Arc<Shader>>, &'static str> {
    use baremetal_shader::HwStage;
    let entry = |pair: usize| {
        // SAFETY: the caller supplies all eight pairs.
        unsafe {
            let ptr = slot.add(16 * pair).cast::<usize>().read_unaligned();
            let size = slot.add(16 * pair + 8).cast::<usize>().read_unaligned();
            (ptr, size)
        }
    };
    let piece = |pair: usize| -> Option<&[u8]> {
        let (ptr, size) = entry(pair);
        // SAFETY: as the caller says; the pieces are the title's, of the size it gives.
        unsafe {
            (ptr != 0 && size != 0 && size <= 1 << 22)
                .then(|| std::slice::from_raw_parts(ptr as *const u8, size))
        }
    };
    // The pixel program's input enables and user SGPR count, from the register image (pair 0).
    let ps_input = piece(0).and_then(baremetal_shader::emit::graphics::ps_input_ena);
    let ps_user_sgprs = piece(0).and_then(baremetal_shader::emit::graphics::ps_user_sgprs);
    let make = |stage, name, code, meta| match baremetal_shader::emit::graphics::container_with_root(stage, code, meta, ps_input, ps_user_sgprs, root) {
        Ok(c) => Ok(shader(name, &c)),
        Err(e) => {
            tracing::warn!(stage = name, error = %e, "a guessed graphics piece is no program");
            Err("a graphics piece whose shader could not be inferred")
        }
    };
    // The vertex program is the VS stage (pair 4/5), or the GS stage (pair 6/7) when that is
    // empty: GFX10 runs vertex work in the GS stage as NGG primitive shaders.
    let (code, meta) = match (piece(4), piece(5)) {
        (Some(code), Some(meta)) => (code, meta),
        _ => match (piece(6), piece(7)) {
            (Some(code), Some(meta)) => (code, meta),
            // shortcut: no vertex producer means the slot is skipped, decode stage registers
            // before attempting a mesh pipeline here.
            _ if (4..8).all(|pair| entry(pair) == (0, 0)) => return Ok(Vec::new()),
            _ => return Err("missing or invalid vertex code or metadata"),
        },
    };
    let vs = make(HwStage::Vs, "vertex", code, meta)?;
    let mut shaders = vec![vs];
    match (piece(2), piece(3)) {
        (Some(code), Some(meta)) => shaders.push(make(HwStage::Ps, "pixel", code, meta)?),
        _ if entry(2) == (0, 0) && entry(3) == (0, 0) => {}
        _ => return Err("missing or invalid pixel code or metadata"),
    }
    Ok(shaders)
}

/// Device method 0x218: a compute pipeline. The description is a root signature pointer and one
/// 0x60-byte record, the pieces an `FSPX` part is made of (observed at run time, as the console
/// runtime takes them): pointer and size of the pipeline registers (kind 0, 0x1c bytes), of the
/// hash (kind 1, 0x14), of the GFX10 code (kind 6) and of the metadata (kind 7); more fields
/// follow that are not read. The GDK reference's DeserializeComputePipelineStateX description
/// agrees: the root signature, then the packet, its metadata, and the CS stage's code and
/// metadata, and nothing after (0x48 bytes), so what follows is not part of it. The root signature's blob goes into the part too
/// ([`baremetal_shader::native::FSPX_ROOT_SIGNATURE`]): it sizes the program's root constants.
pub(crate) extern "system" fn create_compute_pieces(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !console_compute() {
        return object::E_NOTIMPL;
    }
    if desc.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the title passes a description of this layout.
        let root = crate::root::blob_of(unsafe { desc.cast::<This>().read_unaligned() });
        // SAFETY: as above.
        if let Some(container) = unsafe { compute_container(root.as_deref(), desc.add(8)) } {
            return hand_out(
                vec![shader("compute", &container)],
                None,
                iid,
                out,
            );
        }
    }
    create_unread_at(0x218, desc, iid, out)
}

/// A container with the `ACCC` part of the pieces at `record` (see [`create_compute_pieces`]),
/// and of the root signature blob `root` if there is one.
///
/// # Safety
/// `record` points at four (pointer, size) pairs.
#[cfg(target_os = "macos")]
unsafe fn compute_container(root: Option<&[u8]>, record: *const u8) -> Option<Vec<u8>> {
    const KINDS: [u32; 4] = [0, 1, 6, 7];
    let mut pieces: Vec<(u32, &[u8])> = Vec::with_capacity(KINDS.len() + 1);
    for (i, kind) in KINDS.into_iter().enumerate() {
        // SAFETY: as the caller says.
        let (ptr, size) = unsafe {
            (
                record.add(16 * i).cast::<usize>().read_unaligned(),
                record.add(16 * i + 8).cast::<usize>().read_unaligned(),
            )
        };
        if ptr == 0 || size == 0 || size > 1 << 22 {
            return None;
        }
        // SAFETY: the title's piece of `size` bytes.
        pieces.push((kind, unsafe {
            std::slice::from_raw_parts(ptr as *const u8, size)
        }));
    }
    pieces.extend(root.map(|r| (baremetal_shader::native::FSPX_ROOT_SIGNATURE, r)));
    let mut part = vec![0u8; 0x10 + 16 * pieces.len()];
    for (i, (kind, bytes)) in pieces.iter().enumerate() {
        let at = part.len().next_multiple_of(16);
        part.resize(at, 0);
        let entry: Vec<u8> = [*kind, at as u32, bytes.len() as u32, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        part[0x10 + 16 * i..0x20 + 16 * i].copy_from_slice(&entry);
        part.extend_from_slice(bytes);
    }
    let header: Vec<u8> = [u32::from_le_bytes(*b"FSPX"), 1, pieces.len() as u32, part.len() as u32]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    part[..16].copy_from_slice(&header);
    Some(baremetal_shader::dxbc::build(&[(baremetal_shader::FourCC::ACCC, &part)]))
}

/// Debugging (`BAREMETAL_DUMP_DESC=1`): the first descriptions of each slot, with the bytes behind
/// every (pointer, length) pair in them, to stderr.
fn dump_description(slot: usize, desc: *const u8) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNTS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one_at_a_time = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n = COUNTS[usize::from(slot == 0x218)].fetch_add(1, Ordering::Relaxed);
    if n >= 50 {
        return;
    }
    // SAFETY: a debugging read of the title's description and of what it points at.
    unsafe {
        let words: Vec<u64> = (0..192).map(|i| desc.cast::<u64>().add(i).read_unaligned()).collect();
        eprintln!("DESC {slot:#x} #{n}");
        for (i, w) in words.chunks(4).enumerate() {
            eprintln!("  +{:#05x} {:016x} {:016x} {:016x} {:016x}", i * 32, w[0], w[1], w[2], w[3]);
        }
        if std::env::var_os("BAREMETAL_DUMP_STATE").is_some() && n < 6 {
            // The block of host pointers at the end of each stage slot: what each points at.
            for w in [0x110usize, 0x118, 0x128, 0x130] {
                let p = words[(8 + w) / 8];
                let q = p & 0xffff_ffff;
                for (tag, p) in [("full", p), ("low32", q)] {
                    if (0x1_0000_0000..0x7fff_ffff_ffff).contains(&p) || (tag == "low32" && p > 0x10000) {
                        let bytes = std::slice::from_raw_parts(p as *const u8, 0x100);
                        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                        eprintln!("  STATEPTR slot0+{w:#x} {tag} {p:#x} {hex}");
                    }
                }
            }
        }
        for i in 0..191 {
            let (p, len) = (words[i], words[i + 1]);
            if (0x1_0000_0000..0x7fff_ffff_ffff).contains(&p) && len > 0 && len <= 0x4000 {
                let bytes = std::slice::from_raw_parts(p as *const u8, (len as usize).min(if n < 3 { 0x1000 } else { 48 }));
                if let Some(dir) = std::env::var_os("BAREMETAL_DUMP_DESC_DIR")
                    && n < 12
                {
                    let all = std::slice::from_raw_parts(p as *const u8, len as usize);
                    let _ = std::fs::write(
                        std::path::Path::new(&dir).join(format!("{slot:x}_{n}_{:03x}.bin", i * 8)),
                        all,
                    );
                }
                let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                eprintln!("  BLOB +{:#x} ptr={p:#x} len={len:#x} {hex}", i * 8);
            }
        }
    }
}

fn create_unread_at(
    slot: usize,
    _desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if std::env::var_os("BAREMETAL_GUESS_GRAPHICS").is_some() {
        tracing::info!(slot, "a pipeline created without shaders");
    }
    if std::env::var_os("BAREMETAL_DUMP_DESC").is_some() && !_desc.is_null() {
        dump_description(slot, _desc);
    }
    hand_out(
        Vec::new(),
        #[cfg(target_os = "macos")]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole stream.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    if std::env::var_os("BAREMETAL_TRACE_STREAM").is_some() {
        trace_stream(stream);
    }
    #[allow(unused_variables)]
    let (shaders, graphics) = read_stream(stream, copy);
    hand_out(
        shaders,
        #[cfg(target_os = "macos")]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

/// Debugging (`BAREMETAL_TRACE_STREAM=1`): each distinct sequence of subobject types, with the
/// first stream that had it in full.
fn trace_stream(stream: &[u8]) {
    static SEEN: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());
    let mut kinds = Vec::new();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        kinds.push(kind);
        match subobject(kind) {
            Some((size, _)) => at += size,
            None => break,
        }
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 40 && !seen.contains(&kinds) {
        let hex: String = stream.iter().take(0x300).map(|b| format!("{b:02x}")).collect();
        eprintln!("STREAM kinds={kinds:?} size={:#x} {hex}", stream.len());
        seen.push(kinds);
    }
}

#[cfg(target_os = "macos")]
type Graphics = crate::native::state::Graphics;
#[cfg(not(target_os = "macos"))]
type Graphics = ();

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state. Its pointers (shader code, input elements) must be
/// valid: the title's own, or the pre-build's.
fn read_stream(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    let mut shaders = Vec::new();
    #[allow(unused_mut, clippy::let_unit_value)]
    let mut graphics = Graphics::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        if matches!(kind, 9 | 13 | 25..=29 | 100..=102) {
            let word = u32::from_le_bytes(stream[at + 4..at + 8].try_into().expect("4 bytes"));
            crate::kit::note("pipeline subobject skipped:", || format!("kind {kind} first word {word:#x}"));
        }
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*stream.as_ptr().add(at + 8).cast::<Bytecode>() };
            shaders.extend(shader(stage, code));
        }
        #[cfg(target_os = "macos")]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, stream.as_ptr().add(at))
        };
        at += size;
    }
    (shaders, graphics)
}

/// A described stream for native draw-path tests, with the same creation and shader ownership
/// as a title stream. `stream` includes its subobject headers and live bytecode pointers.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_stream(stream: &[u8]) -> This {
    let desc = StreamDesc { size: stream.len(), stream: stream.as_ptr() };
    let mut out = std::ptr::null();
    assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out), crate::object::S_OK);
    out
}

/// A compute pipeline whose shader is `code` (a container, or any bytes).
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_compute(code: &[u8]) -> This {
    let head = ComputeHead {
        root: std::ptr::null(),
        stage: Bytecode {
            code: code.as_ptr(),
            size: code.len(),
        },
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut out),
        crate::object::S_OK
    );
    out
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Pipeline>(this, |_| {
        #[cfg(target_os = "macos")]
        crate::native::glue::pipeline_released(this);
    })
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table::new("pipeline", f)
};

// SAFETY: as `make::Pending`: the graphics state's input elements point
// into its own names, and it is only read.

/// A descriptor changed after loading, on the native host's own path.
#[cfg(all(test, target_os = "macos"))]
mod changed_descriptor_tests {
    use super::*;

    /// The container made from a compute description's pieces (wave32, 32 threads, 5 user SGPRs,
    /// a raw UAV of the table at user data 4), translated with the host's options, is refused
    /// naming the dword the code changed after loading it and how: the text the refusal log line
    /// shows.
    #[test]
    fn the_host_refuses_a_descriptor_changed_after_loading_naming_the_dword() {
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let program = |change: &[u32]| {
            let mut code = vec![
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            ];
            code.extend_from_slice(change);
            code.extend([
                0x7E02_0280, // v_mov_b32 v1, 0
                0xE070_0000,
                0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
                0xBF81_0000, // s_endpgm
            ]);
            let code = words(&code);
            // Thread-group size 32, 1, 1; wave32; 16 VGPRs; 5 user SGPRs.
            let registers = words(&[0, 0, 0, 32 | 1 << 16, 1 | 1 << 4 << 16, 1, 5 << 1]);
            let mut uav = [0u8; 32];
            uav[0] = 0x41;
            uav[4..6].copy_from_slice(&[3, 3]);
            uav[16] = 1;
            uav[20..23].copy_from_slice(&[4, 4, 0]);
            let mut metadata = words(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
            metadata.extend([0x40, 4, 1, 0]);
            metadata.extend(uav);
            metadata.extend([0x43].into_iter().chain([0; 31]));
            let size = metadata.len() as u32 - 0x14;
            metadata[4..8].copy_from_slice(&size.to_le_bytes());
            let pieces = [registers, vec![0; 0x14], code, metadata];
            let mut record = Vec::new();
            for p in &pieces {
                record.extend((p.as_ptr() as u64).to_le_bytes());
                record.extend((p.len() as u64).to_le_bytes());
            }
            // SAFETY: four pairs over live vectors.
            unsafe { compute_container(None, record.as_ptr()) }.expect("a container")
        };
        let prefix = "a descriptor changed after loading: ";
        for (change, why) in [
            (&[0xBE8A_03C0][..], "dword 2 is a constant"), // s_mov_b32 s10, 64
            // s_add_u32 s8, s8, 16; s_addc_u32 s9, s9, 0
            (&[0x8008_9008, 0x8209_8009], "dword 0 added to (s_add, s_sub...)"),
        ] {
            let err = crate::native::shaders::translate(&program(change)).err().expect("refused");
            assert!(err.ends_with(&format!("{prefix}{why} is not supported")), "{err}");
        }
    }
}

#[cfg(test)]
mod tests {
    /// The slow-translation line names a container by the hash the pipeline lines print.
    #[cfg(target_os = "macos")]
    #[test]
    fn slow_translations_are_named_by_the_shader_hash() {
        let container = b"a console container";
        let (hash, stage) = crate::shader_cache::translation_names(container, &Err("refused at 0x10".into()));
        assert_eq!(hash, super::Shader::new("pixel", container).hash);
        assert_eq!(stage, "refused");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    /// Compute first-binds flush at once so a mid-session / warm archive replace still sees them;
    /// revert to size-only (≥64 KiB) to fail small-compute urgency.
    #[cfg(target_os = "macos")]
    #[test]
    fn large_compute_first_bind_flushes_urgently() {
        assert!(super::first_bind_flush_urgent("compute", 64 * 1024));
        assert!(super::first_bind_flush_urgent("compute", 170_592));
        assert!(super::first_bind_flush_urgent("compute", 64 * 1024 - 1), "small compute must not wait for WRITE_EVERY=64");
        assert!(super::first_bind_flush_urgent("compute", 1), "any compute first-bind is urgent");
        assert!(!super::first_bind_flush_urgent("compute", 0), "empty container is not a real bind");
        assert!(!super::first_bind_flush_urgent("pixel", 170_592));
        assert!(!super::first_bind_flush_urgent("mesh", 170_592));
    }

    /// Rewriting the first-binds file must keep earlier hashes (replace must not drop needed ones).
    #[cfg(target_os = "macos")]
    #[test]
    fn first_binds_rewrite_keeps_earlier_hashes() {
        let mut list = crate::prewarm::FirstBinds::parse("aaaaaaaaaaaaaaaa\n");
        assert!(list.add("bbbbbbbbbbbbbbbb"));
        let text = list.flush().expect("flush writes the full list, not only the tail");
        assert!(text.contains("aaaaaaaaaaaaaaaa"), "replace must keep the earlier hash");
        assert!(text.contains("bbbbbbbbbbbbbbbb"));
        let again = crate::prewarm::FirstBinds::parse(&text);
        assert!(again.contains("aaaaaaaaaaaaaaaa"));
        assert!(again.contains("bbbbbbbbbbbbbbbb"));
    }

    /// A description's ES, HS, LS and FS pieces are named when either of their pairs is set.
    #[test]
    fn unread_stages_names_the_pieces_we_skip() {
        let mut pairs = [(0usize, 0usize); 16];
        pairs[2] = (0x1000, 0x40);
        pairs[4] = (0x2000, 0x80);
        assert!(super::unread_stages(&pairs).is_empty(), "PS and VS are read");
        pairs[11] = (0x3000, 0x20);
        pairs[12] = (0x4000, 0x100);
        assert_eq!(super::unread_stages(&pairs), ["HS", "LS"]);
    }

    use super::*;
    use crate::object::{S_OK, slot};

    #[test]
    fn shared_container_preserves_the_selected_mesh_and_pixel_stages() {
        let bytes = b"synthetic multi-program container identity";
        let mesh = shader("mesh", bytes);
        let pixel = shader("pixel", bytes);
        assert_eq!((mesh.stage, pixel.stage), ("mesh", "pixel"));
        assert!(!Arc::ptr_eq(&mesh, &pixel));
        assert!(Arc::ptr_eq(&mesh, &shader("mesh", bytes)));
        assert!(Arc::ptr_eq(&pixel, &shader("pixel", bytes)));
    }

    /// A registered shader is translated without anyone calling `native()`.
    #[cfg(target_os = "macos")]
    #[test]
    fn registered_shaders_translate_ahead() {
        let s = shader("prewarm-test", b"not a container, prewarm test");
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while s.native.get().is_none() && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(s.native.get().is_some_and(|r| r.is_err()));
    }

    #[test]
    fn the_prewarm_pool_keeps_only_translations_it_cannot_read_back() {
        assert!(!keeps_translation(false, true, false), "a shader no one waits for: disk cache only");
        assert!(keeps_translation(true, true, false), "an early first bind or a put-off pipeline's");
        assert!(keeps_translation(false, false, false), "no disk cache to read it back from");
        assert!(keeps_translation(false, true, true), "dumping every container");
    }

    /// A translation in the disk cache counts as made: a pipeline is not put off for it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_shader_translated_ahead_into_the_disk_cache_is_ready() {
        let s = Shader::for_test("compute", b"not a container, translated ahead");
        assert!(!s.native_ready());
        s.ahead.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(s.native_ready());
        assert!(s.native.get().is_none(), "nothing held in memory");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn guessed_graphics_skips_vertexless_slots_and_lowers_depth_only() {
        let code = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        };
        let pixel = code(&[
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_180F,
            0, // exp mrt0 v0, v0, v0, v0 done vm
            0xBF81_0000, // s_endpgm
        ]);
        let vertex = code(&[
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_08CF,
            0, // exp pos0 v0, v0, v0, v0 done
            0xBF81_0000, // s_endpgm
        ]);
        let meta = [0u8; 0x10];
        let piece = |bytes: &[u8]| [bytes.as_ptr() as usize, bytes.len()];
        let read = |pairs: &[[usize; 2]; 8]| {
            // SAFETY: pairs covers the slot's eight entries and the live slices above back them.
            unsafe { graphics_containers(None, pairs.as_ptr().cast()) }
        };
        let mut pairs = [[0; 2]; 8];
        pairs[2] = piece(&pixel);
        pairs[3] = piece(&meta);
        assert!(read(&pairs).unwrap().is_empty());
        pairs[4] = piece(&vertex);
        assert_eq!(read(&pairs).err(), Some("missing or invalid vertex code or metadata"));
        pairs[2] = [0; 2];
        pairs[3] = [0; 2];
        pairs[5] = piece(&meta);
        let depth_only = read(&pairs).unwrap();
        assert_eq!(depth_only.len(), 1);
        assert_eq!(depth_only[0].native().unwrap().stage, baremetal_shader::HwStage::Vs);
    }

    /// The root signature of a graphics description (+0) reaches the guessed programs' parts,
    /// where its flags place the heaps (`native::graphics_heaps`, #11): the part ends with the
    /// blob, its size and the tag `RTS0`. The root parameters are guessed as without it (b500 at
    /// user data 0 stretched up to the table at 3), and a part made without one has no tag.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_graphics_descriptions_root_signature_reaches_its_programs_parts() {
        let code: Vec<u8> = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0xF800_08CF,
            0, // exp pos0 v0, v0, v0, v0 done
            0xBF81_0000, // s_endpgm
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        // Metadata: a 0x10-byte header, b500 (slot 0) at user data 0, a table (slot 1) at 3.
        let record = |kind: u8, root: u8, user_data: u8, slot: u8| {
            let mut r = [0u8; 32];
            r[0] = 0x41;
            r[4] = kind;
            r[5] = root;
            r[20..23].copy_from_slice(&[4, user_data, slot]);
            r
        };
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        meta[14] = 2;
        meta.extend(record(2, 0, 0, 0));
        meta.extend(record(0, 3, 3, 1));
        let mut end = [0u8; 32];
        end[0] = 0x43;
        meta.extend(end);
        // RTS0 1.0: two parameters, constants of 2 dwords and a table (no ranges).
        let root: Vec<u8> = [1u32, 2, 24, 0, 0, 0, 1, 0, 48, 0, 0, 60, 0, 0, 2, 0, 0, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let piece = |bytes: &[u8]| [bytes.as_ptr() as usize, bytes.len()];
        let mut pairs = [[0; 2]; 8];
        pairs[4] = piece(&code);
        pairs[5] = piece(&meta);
        let part = |root: Option<&[u8]>| {
            // SAFETY: pairs covers the slot's eight entries and the live slices above back them.
            let stages = unsafe { graphics_containers(root, pairs.as_ptr().cast()) }.unwrap();
            let bytes = stages[0].container.lock().unwrap().clone();
            let c = baremetal_shader::Container::parse(&bytes).unwrap();
            c.part(baremetal_shader::FourCC::ACCC).unwrap().data.to_vec()
        };
        let constants = |part: &[u8]| {
            let p = baremetal_shader::native_programs(part).unwrap().remove(0);
            p.layout
                .iter()
                .find(|r| r.root == baremetal_shader::native::RootType::Constants)
                .map(|r| (r.user_data, r.sgprs))
        };
        let (with, without) = (part(Some(&root)), part(None));
        let trailer = [&root[..], &(root.len() as u32).to_le_bytes(), b"RTS0"].concat();
        assert!(with.ends_with(&trailer), "the part does not end with the root signature");
        assert!(!without.ends_with(b"RTS0"));
        assert_eq!(constants(&with), Some((0, 3)));
        assert_eq!(constants(&without), Some((0, 3)));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.lock().unwrap().clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
    }

}

/// The container the host makes from a compute description's pieces: wave32 code of 32 threads
/// with `user_sgprs` user SGPRs and `records` (32-byte `0x41` records), as the title passes them.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_compute_container(code: &[u32], records: &[[u8; 32]], user_sgprs: u32) -> Vec<u8> {
    test_compute_container_of(code, records, user_sgprs, 32, false)
}

/// [`test_compute_container`] of `threads` x 1 x 1 in a group, in 64-lane waves if `wave64`.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_compute_container_of(code: &[u32], records: &[[u8; 32]], user_sgprs: u32, threads: u32, wave64: bool) -> Vec<u8> {
    let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // Thread-group size `threads`, 1, 1; the wave size; 16 VGPRs (granules of 8, or 4 in wave64).
    let (flags, granules) = if wave64 { (0, 3) } else { (1 << 4 << 16, 1) };
    let registers = words(&[0, 0, 0, threads | 1 << 16, 1 | flags, granules, user_sgprs << 1]);
    let code = words(code);
    let mut metadata = words(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
    metadata.extend([0x40, 4, records.len() as u8, 0]);
    records.iter().for_each(|r| metadata.extend(r));
    metadata.extend([0x43].into_iter().chain([0; 31]));
    let size = metadata.len() as u32 - 0x14;
    metadata[4..8].copy_from_slice(&size.to_le_bytes());
    let pieces = [registers, vec![0; 0x14], code, metadata];
    let mut record = Vec::new();
    for p in &pieces {
        record.extend((p.as_ptr() as u64).to_le_bytes());
        record.extend((p.len() as u64).to_le_bytes());
    }
    // SAFETY: four pairs over live vectors.
    unsafe { compute_container(None, record.as_ptr()) }.expect("a container")
}

#[cfg(all(test, target_os = "macos"))]
mod pieces_tests {
    use super::*;

    fn container_of(code: &[u32], records: &[[u8; 32]]) -> Vec<u8> {
        test_compute_container(code, records, 5)
    }

    #[test]
    fn graphics_container_is_released_once_on_disk_and_read_back() {
        let b = test_compute_container(&[0xBF81_0000], &[], 5);
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        let s = Shader::new("vertex", &b);
        crate::prewarm::keep(dir, &s.hash, &b);
        s.release_if_kept(Some(dir));
        assert!(s.container.lock().unwrap().is_empty());
        assert_eq!(s.container_from(Some(dir)).unwrap(), b);
    }

    #[test]
    fn a_released_container_still_translates() {
        let b = test_compute_container(&[0xBF81_0000], &[], 5);
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        for stage in ["compute", "vertex"] {
            let s = Shader::new(stage, &b);
            let before = held_by_kind();
            crate::prewarm::keep(dir, &s.hash, &b);
            s.release_if_kept(Some(dir));
            assert!(s.container.lock().unwrap().is_empty());
            // What the prewarm leaves behind: the first bind translates from the disk copy.
            s.translate_native(Some(dir)).expect("translates from the kept file");
            assert!(s.container.lock().unwrap().is_empty());
            let after = held_by_kind();
            assert!(after.iter().zip(before).all(|(a, b)| *a <= b), "no counter grows or wraps: {before:?} -> {after:?}");
        }
    }

    #[test]
    fn container_stays_when_not_on_disk() {
        let b = test_compute_container(&[0xBF81_0000], &[], 5);
        let dir = tempfile::tempdir().unwrap();
        let s = Shader::new("pixel", &b);
        s.release_if_kept(Some(dir.path()));
        assert_eq!(*s.container.lock().unwrap(), b);
        s.release_if_kept(None);
        assert_eq!(*s.container.lock().unwrap(), b);
    }

    #[test]
    fn damaged_file_falls_back_to_title_memory_or_fails() {
        let b = test_compute_container(&[0xBF81_0000], &[], 5);
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        let s = Shader::new("mesh", &b);
        crate::prewarm::keep(dir, &s.hash, &b);
        s.release_if_kept(Some(dir));
        std::fs::write(dir.join(&s.hash), b"cut").unwrap();
        let err = s.container_from(Some(dir)).unwrap_err();
        assert!(err.contains("no longer in title memory"), "{err}");
        std::fs::remove_file(dir.join(&s.hash)).unwrap();
        let err = s.container_from(Some(dir)).unwrap_err();
        assert!(err.contains("no longer in title memory"), "{err}");
    }

    #[test]
    fn builder_pipeline_is_tagged_before_prewarming_releases_its_container() {
        let mut root = [0u8; 32];
        root[0] = 0x41;
        root[4..6].copy_from_slice(&[2, 0]); // CBV, root constants
        root[16] = 2;
        root[20..23].copy_from_slice(&[2, 16, 0]);
        let bytes = container_of(&[0xBF81_0000], &[root]);
        assert!(is_builder_container(&bytes));
        let c = baremetal_shader::Container::parse(&bytes).unwrap();
        let part = c.part(baremetal_shader::FourCC::ACCC).unwrap().data;
        let dxil = baremetal_shader::dxbc::build(&[(baremetal_shader::FourCC::DXIL, part)]);
        assert!(is_builder_container(&dxil));
        assert!(!is_builder_container(b"malformed"));
        assert!(!is_builder_container(&container_of(&[0xBF81_0000], &[])));
        assert!(!Shader::new("pixel", &bytes).builder);
        // With the builder on (`BAREMETAL_BVH_BUILDER=1`): builder programs only, and in the cache key.
        let o = crate::native::shaders::options();
        let fenced = |on, c: &[u8]| crate::native::shaders::fenced_builder(on, c, o).builder_fenced;
        assert!(fenced(true, &bytes) && fenced(true, &dxil));
        assert!(!fenced(false, &bytes));
        assert!(!fenced(true, &container_of(&[0xBF81_0000], &[])));
        let key = |on| format!("{:?}", crate::native::shaders::fenced_builder(on, &bytes, o));
        assert_ne!(key(true), key(false));
        let shader = shader("compute", &bytes);
        assert!(shader.builder);
        let _ = shader.native();
        assert!(shader.container.lock().unwrap().is_empty());
        // Two pipeline creations sharing a shader still inherit its tag after prewarm.
        for _ in 0..2 {
            let mut out = std::ptr::null();
            assert_eq!(hand_out(vec![shader.clone()], None, &PIPELINE_IIDS[0], &mut out), object::S_OK);
            assert!(is_builder(out));
            assert_eq!(release(out), 0);
        }
        assert!(!is_builder(std::ptr::null()));
    }

    /// A root-descriptor record of the test container: `kind` (0 SRV, 3 UAV) in root parameter
    /// `slot`, at user data `user_data`.
    fn descriptor(kind: u8, slot: u8, user_data: u8) -> [u8; 32] {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4..6].copy_from_slice(&[kind, 1]);
        r[20..23].copy_from_slice(&[4, user_data, slot]);
        r
    }

    /// The BVH builder's copy programs (#496) take a root SRV in parameter 0, a root UAV in
    /// parameter 1 and root constants: the tag comes from the descriptors the program uses, since
    /// the translation lists no root views for programs that read title memory.
    #[test]
    fn a_builder_program_of_the_copy_shape_is_tagged() {
        let mut constants = [0u8; 32];
        constants[0] = 0x41;
        constants[4..6].copy_from_slice(&[2, 0]);
        constants[16] = 4;
        constants[20..23].copy_from_slice(&[4, 20, 2]);
        let copy = container_of(&[0xBF81_0000], &[descriptor(0, 0, 16), descriptor(3, 1, 18), constants]);
        assert_eq!(builder_container(&copy), (true, true));
        let shader = shader("compute", &copy);
        assert!(shader.builder && shader.builder_copy);
        let mut out = std::ptr::null();
        assert_eq!(hand_out(vec![shader.clone()], None, &PIPELINE_IIDS[0], &mut out), object::S_OK);
        assert!(is_builder(out) && is_builder_copy(out));
        assert_eq!(release(out), 0);
        assert!(!is_builder_copy(std::ptr::null()));
        // Two writable views (the builder's node writers' shape) or the views swapped: a builder
        // program, not a copy.
        let two_uavs = container_of(&[0xBF81_0000], &[descriptor(3, 0, 16), descriptor(3, 1, 18), constants]);
        assert_eq!(builder_container(&two_uavs), (true, false));
        let swapped = container_of(&[0xBF81_0000], &[descriptor(3, 0, 16), descriptor(0, 1, 18), constants]);
        assert_eq!(builder_container(&swapped), (true, false));
        // The copy shape without the builder's spilled parameters is not the builder's.
        let low = container_of(&[0xBF81_0000], &[descriptor(0, 0, 0), descriptor(3, 1, 2)]);
        assert_eq!(builder_container(&low), (false, false));
        assert_eq!(builder_container(b"malformed"), (false, false));
    }

    /// On the native host's path (the container made from the title's pieces, translated with
    /// the host's options), a buffer descriptor's address, dword 1 (#545) and dword 3 (issue #1)
    /// read as data translate; a dword past the descriptor is still refused, and that text is
    /// what the refusal log line shows.
    #[test]
    fn the_host_refuses_a_descriptor_dword_read_as_data_naming_it() {
        // A table at user data 4 (`s4`): a raw UAV at dword 0, the buffer read at dword 8.
        let table = |kind: u8, offset: u8| {
            let mut r = [0u8; 32];
            r[0] = 0x41;
            r[4..6].copy_from_slice(&[kind, 3]);
            r[8] = offset;
            r[16] = 1;
            r[20..23].copy_from_slice(&[4, 4, 0]);
            r
        };
        let program = |read: u32, load: u32| {
            let code = [
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
                load,
                0xFA00_0020, // s_load_dwordx4 (or x8) s[12:..], s[4:5], 0x20
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xE030_1000,
                0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
                read,        // v_mov_b32 v2, s<12 + n>
                0xBF8C_3F70, // s_waitcnt vmcnt(0)
                0x4A02_0501, // v_add_nc_u32 v1, v1, v2
                0xE070_0000,
                0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
                0xBF81_0000, // s_endpgm
            ];
            container_of(&code, &[table(3, 0), table(0, 8)])
        };
        let prefix = "a descriptor's address or format read as data: ";
        let x4 = 0xF408_0302;
        for (read, why) in [
            (0x7E04_020C, "a buffer's base address (dword 0)"),
            (0x7E04_020D, "a buffer's dword 1 (address high bits, stride, swizzle)"),
            (0x7E04_020F, "a buffer's dword 3 (format and type)"),
        ] {
            assert!(crate::native::shaders::translate(&program(read, x4)).is_ok(), "{why}");
        }
        // v_mov_b32 v2, s19 after s_load_dwordx8 s[12:19]: dword 7 of a buffer's.
        let err = crate::native::shaders::translate(&program(0x7E04_0213, 0xF40C_0302))
            .err()
            .expect("a dword past the descriptor is refused");
        assert!(
            err.ends_with(&format!("{prefix}a dword outside the descriptor is not supported")),
            "{err}"
        );
    }

    /// A dispatch of thread counts needs a second translation, after the first let the container go:
    /// it is read again where the title held it, and only if it still is the shader.
    #[test]
    fn a_compute_shader_is_translated_again_for_thread_counts() {
        let counts = |h: &baremetal_shader::emit::HostShader| {
            h.user_data.iter().filter(|u| u.slot == baremetal_shader::emit::DISPATCH_THREADS).count()
        };
        let release = |p| crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
        // `v_mov_b32 v1, <n>; s_endpgm`, a shader of its own each time.
        let container = |n: u32| container_of(&[0x7E02_0280 + n, 0xBF81_0000], &[]);

        let mut held = container(1);
        let p = test_compute(&held);
        let shader = pipeline(p).shaders[0].clone();
        let plain = shader.native().expect("translates").clone();
        assert!(shader.container.lock().unwrap().is_empty());
        let (hash, again) = native_threads(p);
        assert_eq!(hash, shader.hash);
        assert_eq!((counts(&plain), counts(&again.expect("translated again"))), (0, 1), "the count in x");
        release(p);

        // The title wrote over it since: not the shader any more.
        held = container(2);
        let p = test_compute(&held);
        *held.last_mut().unwrap() ^= 1;
        assert_eq!(native_threads(p).1.err().as_deref(), Some("its container changed since the pipeline was made"));
        release(p);

        // The title let it go (an address nothing is mapped at).
        held = container(3);
        let p = test_compute(&held);
        pipeline(p).shaders[0].at.store(0x10, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(native_threads(p).1.err().as_deref(), Some("its container is no longer in title memory"));
        release(p);
    }

    /// Forces F16_PACKED off for linked mesh+pixel, refuses without panic, caches per LinkKey.
    #[cfg(target_os = "macos")]
    #[test]
    fn native_linked_no_f16_packed_disables_f16_and_caches_refusal() {
        let before = baremetal_shader::emit::f16_packed_enabled();
        let mesh = Shader::for_test("mesh", b"off-lock linked no-f16 mesh, non-container");
        let pixel = Shader::for_test("pixel", b"off-lock linked no-f16 pixel, non-container");
        let other = Shader::for_test("pixel", b"off-lock linked no-f16 other pixel");

        let first = mesh.native_linked_no_f16_packed(Some(&pixel));
        assert!(first.is_err(), "invalid container must refuse");
        assert_eq!(baremetal_shader::emit::f16_packed_enabled(), before);

        let second = mesh.native_linked_no_f16_packed(Some(&pixel));
        assert_eq!(first.as_ref().err(), second.as_ref().err());

        // A different LinkKey is a separate slot (not the cached pair above).
        let other_err = mesh.native_linked_no_f16_packed(Some(&other));
        assert!(other_err.is_err());
        assert!(
            linked_no_f16_slots()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&mesh.linked_key(Some(&other)))
                .is_some_and(|slot| slot.get().is_some()),
            "other pixel pair must be cached under its own LinkKey"
        );
        // The f16_packed=1 linked map must stay untouched.
        assert!(!mesh.linked_in_memory(Some(&pixel)));
        assert!(!mesh.linked_in_memory(Some(&other)));

        baremetal_shader::emit::with_f16_packed_disabled(|| {
            assert!(!baremetal_shader::emit::f16_packed_enabled());
            let again = mesh.native_linked_no_f16_packed(Some(&pixel));
            assert!(again.is_err());
            assert!(!baremetal_shader::emit::f16_packed_enabled());
        });
        assert_eq!(baremetal_shader::emit::f16_packed_enabled(), before);
    }

    /// Forces F16_PACKED off, refuses an invalid container without panic, caches in `native_no_f16`.
    #[cfg(target_os = "macos")]
    #[test]
    fn native_no_f16_packed_disables_f16_and_caches_refusal() {
        let before = baremetal_shader::emit::f16_packed_enabled();
        let s = Shader::for_test("compute", b"not a container, no-f16 retry");
        assert!(s.native_no_f16.get().is_none());

        let first = s.native_no_f16_packed();
        assert!(first.is_err(), "invalid container must refuse: {first:?}");
        assert_eq!(baremetal_shader::emit::f16_packed_enabled(), before);
        assert!(s.native_no_f16.get().is_some_and(|r| r.is_err()));

        let second = s.native_no_f16_packed();
        assert_eq!(first.as_ref().unwrap_err(), second.as_ref().unwrap_err());
        // Nested disable must restore the outer force-off (with_f16_packed_disabled nesting).
        baremetal_shader::emit::with_f16_packed_disabled(|| {
            assert!(!baremetal_shader::emit::f16_packed_enabled());
            let again = s.native_no_f16_packed();
            assert!(again.is_err());
            assert!(!baremetal_shader::emit::f16_packed_enabled());
        });
        assert_eq!(baremetal_shader::emit::f16_packed_enabled(), before);
    }

    /// A pixel shader keeps its container once translated: its integer-target translation is
    /// made when the title holds the container nowhere any more (`at` 0).
    #[test]
    fn a_pixel_shader_translates_for_integer_targets_after_the_title_freed_its_container() {
        // `exp mrt0 v0, v1, v1, v0 vm; exp mrt1 v2, off, off, off done vm; s_endpgm`.
        let code: Vec<u8> = [0xF800_100Fu32, 0x0001_0100, 0xF800_1811, 0x0000_0002, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut meta = [0; 0x10];
        meta[12] = 0x40;
        let c = baremetal_shader::emit::graphics::container(baremetal_shader::native::HwStage::Ps, &code, &meta).unwrap();
        let s = shader("pixel", &c);
        assert_eq!(s.at.load(std::sync::atomic::Ordering::Relaxed), 0, "not in title memory");
        s.native().expect("translates");
        s.translate_targets(0b10).expect("translated for an integer mrt1");

        // Integer-target pixel shaders translate directly without first translating `integer_targets: 0`.
        let direct = Shader::for_test("pixel", &c);
        assert!(!direct.native_in_memory());
        direct.translate_targets(0b10).expect("direct integer mrt1 translation");
        assert!(
            !direct.native_in_memory(),
            "translate_targets must not trigger an unused integer_targets=0 native() translation"
        );
    }

    /// On the native host's path (the container made from the title's pieces, translated with
    /// the host's options: two host waves of 32 lanes, title memory zero-copy), a whole-wave
    /// section value without a shape is refused naming the first step the simulation does not
    /// model; that text is what the refusal log line shows. The group is two 64-lane waves, which
    /// takes the fast path (lockstep takes it only in the paired form, off by default); a 32-lane
    /// wave runs in lockstep since #57.
    #[test]
    fn the_host_refuses_a_whole_wave_section_naming_its_step() {
        // A raw UAV of the table at user data 4 (`s4`).
        let mut uav = [0u8; 32];
        uav[0] = 0x41;
        uav[4..6].copy_from_slice(&[3, 3]);
        uav[16] = 1;
        uav[20..23].copy_from_slice(&[4, 4, 0]);
        let program = |step: &[u32]| {
            let mut code = vec![
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
                0x7E02_0280, // v_mov_b32 v1, 0
                0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
            ];
            code.extend_from_slice(step);
            code.extend([
                0xBEFE_0402, // s_mov_b64 exec, s[2:3]
                0xE070_0000,
                0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
                0xBF81_0000, // s_endpgm
            ]);
            test_compute_container_of(&code, &[uav], 5, 128, true)
        };
        let prefix = "a whole-wave section step the simulation does not follow: ";
        for (step, why) in [
            (&[0x0802_0100][..], "a VALU operation it does not model"), // v_sub_f32 v1, v0, v0
            // v_mov_b32_dpp v1, v0 row_shr:1: each lane its neighbour's value.
            (&[0x7E02_02FA, 0xFF01_1100], "a value that is no reduction or prefix"),
        ] {
            // Without lockstep's paired retry, which is on by default since #376 and translates
            // these programs: this checks the refusal of the paths before it.
            let o = baremetal_shader::emit::Options { paired_waves: false, ..crate::native::shaders::options() };
            let Err(err) = baremetal_shader::emit::translate_with(&program(step), o) else { panic!("refused") };
            let err = err.to_string();
            assert!(err.ends_with(&format!("{prefix}{why} is not supported")), "{err}");
        }
    }

    /// Four (pointer, size) pairs of a console compute description's record, as the title lays
    /// them out: registers, hash, code, metadata.
    #[test]
    fn a_record_becomes_an_fspx_part_in_a_container() {
        let pieces: [Vec<u8>; 4] = [vec![1; 0x1c], vec![2; 0x14], vec![3; 0x40], vec![4; 0x60]];
        let mut record = Vec::new();
        for p in &pieces {
            record.extend((p.as_ptr() as u64).to_le_bytes());
            record.extend((p.len() as u64).to_le_bytes());
        }
        let root = [5u8; 0x24];
        // SAFETY: four pairs over live vectors.
        let container =
            unsafe { compute_container(Some(&root), record.as_ptr()) }.expect("a container");
        let parsed = baremetal_shader::Container::parse(&container).unwrap();
        let part = parsed.part(baremetal_shader::FourCC::ACCC).expect("an ACCC part").data;
        let word = |at: usize| u32::from_le_bytes(part[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(&part[..4], b"FSPX");
        assert_eq!((word(4), word(8), word(12)), (1, 5, part.len()));
        let rts0 = baremetal_shader::native::FSPX_ROOT_SIGNATURE;
        let all = pieces.iter().map(Vec::as_slice).chain([&root[..]]);
        for (i, (kind, piece)) in [0u32, 1, 6, 7, rts0].into_iter().zip(all).enumerate() {
            let at = 0x10 + 16 * i;
            assert_eq!(word(at), kind as usize);
            let (offset, size) = (word(at + 4), word(at + 8));
            assert_eq!(&part[offset..offset + size], piece);
        }
        // Without a root signature, the four pieces alone.
        // SAFETY: as above.
        let bare = unsafe { compute_container(None, record.as_ptr()) }.expect("a container");
        let parsed = baremetal_shader::Container::parse(&bare).unwrap();
        let part = parsed.part(baremetal_shader::FourCC::ACCC).expect("an ACCC part").data;
        assert_eq!(u32::from_le_bytes(part[8..12].try_into().unwrap()), 4);
        // A missing piece is no container.
        record[16..24].copy_from_slice(&0u64.to_le_bytes());
        // SAFETY: as above.
        assert!(unsafe { compute_container(Some(&root), record.as_ptr()) }.is_none());
    }
}
