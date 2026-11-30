//! Title shaders on the native host: the console container translated to DXIL for a 32-lane
//! host (`Options { wave32_host: true, .. }`: the console's wave64 compute programs run as two host
//! waves), DXIL to a Metal library through the converter (`create_compute_pipeline` and
//! `create_render_pipeline` on the backend: every library is its own file name, because Metal
//! keeps libraries by URL), pipelines cached by the content of their DXIL, and what the host
//! cannot run refused, logged and counted instead of failing the submission.
//!
//! Title memory at addresses the shader computes is found through the page table of
//! `victory_shader`'s "Title memory", which `super::addr` fills with views of the pools
//! themselves (the pool-offset contract). What a translated shader needs
//! from the host that this one does not give yet, and is refused for: buffer views read from the
//! heap by index, and the write marks and view addresses of the shadow-copy design. Graphics
//! pipelines are given the page table as compute ones are, for the vertex and the pixel stage
//! ([`gfx_page_table`]). See docs/metal-backend.md.

use super::list::{Binding, ComputePso};
use super::state::{self, Graphics};
use super::title::{MeshRefusal, Pipe, Title};
use std::collections::HashMap;
use std::rc::Rc;
use victory_backend::resources::*;
use victory_shader::emit::{HostShader, Options};

/// One policy for dispatch and translation, fixed for the process before prewarm workers run.
/// Opting in restores the existing builder path; it does not make refused stages supported.
pub(crate) fn builder_runs() -> bool {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RUNS.get_or_init(|| {
        let runs = builder_requested(std::env::var_os("VICTORY_BVH_BUILDER").as_deref());
        if !runs {
            tracing::info!("ray-tracing structure builder off (VICTORY_BVH_BUILDER=1 runs it)");
        }
        // Same moment: say which ray passes VICTORY_RAY_SKIP leaves out while the builder is held.
        crate::ray_skip::announce();
        runs
    })
}

fn builder_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Why a title pipeline is permanently left uncompiled while the builder is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompileOmission {
    BuilderDisabled,
    RayPassSkipped,
}

impl CompileOmission {
    fn label(self) -> &'static str {
        match self {
            Self::BuilderDisabled => "BVH builder disabled",
            Self::RayPassSkipped => "selected ray pass skipped while BVH builder disabled",
        }
    }
}

static LOGGED_COMPILE_OMISSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COMPILE_OMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn log_compile_omission(omission: CompileOmission) {
    let bit = match omission {
        CompileOmission::BuilderDisabled => 1,
        CompileOmission::RayPassSkipped => 2,
    };
    if LOGGED_COMPILE_OMISSION.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0 {
        tracing::info!(reason = omission.label(), "runtime pipeline compile omission enabled");
    }
}

/// Sibling #926: omit builder / selected ray pipelines while BVH builder is off.
pub(crate) fn compile_omission(builder_pipeline: bool, ray_pass: u8) -> Option<CompileOmission> {
    if builder_runs() {
        None
    } else if builder_pipeline {
        Some(CompileOmission::BuilderDisabled)
    } else if ray_pass != 0 {
        Some(CompileOmission::RayPassSkipped)
    } else {
        None
    }
}

/// Counts a permanent compile omission (prewarm skip or first-use short-circuit).
pub(crate) fn note_compile_omission(omission: CompileOmission) {
    log_compile_omission(omission);
    COMPILE_OMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Pipelines / prewarms left uncompiled because the builder is off (for the frame line / A/B).
pub(crate) fn compile_omissions() -> u64 {
    COMPILE_OMISSIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The translation settings of the native host.
pub fn options() -> Options {
    Options {
        wave32_host: true,
        zero_copy_memory: true,
        bvh_no_hit: !builder_runs(),
        no_if_convert: std::env::var_os("VICTORY_NO_IF_CONVERT").is_some_and(|v| v == "1"),
        no_sync_loops: std::env::var_os("VICTORY_NO_SYNC_LOOPS").is_some_and(|v| v == "1"),
        no_comm_waves: std::env::var_os("VICTORY_NO_COMM_WAVES").is_some_and(|v| v == "1"),
        // Paired form (2 console lanes / host thread): default on. VICTORY_NO_PAIRED_WAVES=1
        // restores the split-half model. Part of the options, so of the shader cache key.
        paired_waves: !std::env::var_os("VICTORY_NO_PAIRED_WAVES").is_some_and(|v| v == "1"),
        ..Options::default()
    }
}

/// A console shader container as DXIL for the native host.
pub fn translate(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, options())
}

/// Cache-key text for native translations of `o` (includes the MSC halves-fallback probe mark).
fn settings_key(o: &Options) -> String {
    format!("{o:?} msc-isolate-halves")
}

/// Whether [`translate`]'s translation is in the disk cache already.
pub fn cached(container: &[u8]) -> bool {
    #[cfg(any(windows, target_os = "macos"))]
    return crate::shader_cache::native_present(container, &settings_key(&options()));
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = container;
        false
    }
}

/// Keeps `container`, as the run is about to translate it, for later warm-ups
/// (`crate::prewarm::keep`); nothing with the shader cache off.
#[cfg(target_os = "macos")]
pub fn keep(container: &[u8]) {
    if let Some(dir) = crate::prewarm::kept_dir() {
        crate::prewarm::keep(&dir, &blake3::hash(container).to_hex()[..16], container);
    }
}

/// The files of the containers earlier runs kept ([`keep`]).
#[cfg(target_os = "macos")]
pub fn kept() -> Vec<std::path::PathBuf> {
    crate::prewarm::kept_dir().map(|dir| crate::prewarm::kept(&dir)).unwrap_or_default()
}

/// The container in one of [`kept`]'s files; `None` if it is damaged.
#[cfg(target_os = "macos")]
pub fn read_kept(file: &std::path::Path) -> Option<Vec<u8>> {
    crate::prewarm::read_kept(file)
}

/// [`victory_shader::emit::translate_with`] through the on-disk cache (`shader_cache::native_shader`):
/// `o` is part of the key ([`settings_key`]).
fn translate_cached(container: &[u8], o: Options) -> Result<HostShader, String> {
    #[cfg(any(windows, target_os = "macos"))]
    return crate::shader_cache::native_shader(container, &settings_key(&o), |c| {
        translate_maybe_halves(c, o)
    });
    #[cfg(not(any(windows, target_os = "macos")))]
    return translate_maybe_halves(container, o);
}

/// Paired compute DXIL that SIGSEGVs MSC falls back to unpaired halves (correct, two simdgroups).
fn translate_maybe_halves(container: &[u8], o: Options) -> Result<HostShader, String> {
    let made = victory_shader::emit::translate_with(container, o).map_err(|e| e.to_string())?;
    #[cfg(target_os = "macos")]
    {
        if o.paired_waves
            && made.stage == victory_shader::HwStage::Cs
            && victory_metal::msc::dxil_crashes_converter(&made.dxil)
        {
            tracing::warn!(
                "paired DXIL crashes Metal Shader Converter; falling back to unpaired halves"
            );
            return victory_shader::emit::translate_with(
                container,
                Options {
                    paired_waves: false,
                    ..o
                },
            )
            .map_err(|e| e.to_string());
        }
    }
    Ok(made)
}

/// A compute shader's container translated for dispatches of thread counts
/// (`Options::thread_counts`).
pub fn translate_threads(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { thread_counts: true, ..options() })
}

/// A vertex shader's rectangle variant: guessed attribute strips or described output expansion.
pub fn translate_rect(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: true, ..options() })
}

/// A guessed vertex shader's container translated for rectangle lists or not, writing the
/// `TEXCOORD` parameters in `extra` (bit n) too: those its pixel shader reads and it does not write;
/// with `pixel_reads`, exporting what its pixel shader reads (`Options::pixel_reads`).
pub fn translate_extra(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() })
}

/// Whether [`translate_extra`]'s translation is in the disk cache already.
pub fn extra_cached(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> bool {
    let o = Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() };
    #[cfg(any(windows, target_os = "macos"))]
    return crate::shader_cache::native_present(container, &settings_key(&o));
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = (container, rect, extra, copy_params, pixel_reads, o);
        false
    }
}

/// A pixel shader's container translated for colour targets of integer formats (bit n: target n).
pub fn translate_targets(container: &[u8], integer: u8) -> Result<HostShader, String> {
    translate_cached(container, Options { integer_targets: integer, ..options() })
}

/// Whether [`translate_targets`]'s translation is in the disk cache already.
pub fn targets_cached(container: &[u8], integer: u8) -> bool {
    let o = Options { integer_targets: integer, ..options() };
    #[cfg(any(windows, target_os = "macos"))]
    return crate::shader_cache::native_present(container, &settings_key(&o));
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = (container, o);
        false
    }
}

/// Bit n set: colour target n has an integer format.
pub fn integer_targets(color: &[Format]) -> u8 {
    color.iter().enumerate().filter(|(n, f)| *n < 8 && f.is_integer()).fold(0, |m, (n, _)| m | 1 << n)
}

/// Whether a described graphics pipeline whose vertex or pixel shader reads title memory at
/// computed addresses is given the page table (as compute, mesh and guessed pipelines always
/// are). `VICTORY_GFX_PAGE_TABLE=0` refuses such a pipeline as before; for comparing pictures.
pub fn gfx_page_table() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GFX_PAGE_TABLE").as_deref() != Ok("0"))
}

/// Whether a described pipeline's rectangle list with stage-in vertex attributes is drawn (as
/// strips, [`state::rect_strip`]). `VICTORY_RECT_STAGE_IN=0` refuses it as before; for comparing
/// pictures.
pub fn rect_stage_in() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RECT_STAGE_IN").as_deref() != Ok("0"))
}

/// What the host cannot give a translated shader (the reason is the refusal's); `memory`: it can
/// give the page table (compute, mesh and guessed graphics shaders, and described graphics
/// shaders unless [`gfx_page_table`] is off). A shader that indexes the resource
/// heap itself is not refused here: the bound heaps are at the converter's heap slots for every
/// stage (`bind_root_render`, `bind_root` in `victory-metal`).
pub fn unsupported(shader: &HostShader, memory: bool) -> Option<&'static str> {
    if shader.memory_writes {
        return Some("marks the pages it writes (translated without zero_copy_memory)");
    }
    if shader.memory && !memory {
        return Some("reads title memory through the page table in a graphics pipeline");
    }
    if shader.view_marks {
        return Some("needs write marks");
    }
    None
}

/// Why a vertex shader and pixel shader cannot be a pipeline of the host, if they cannot.
fn refusal(vs: &HostShader, ps: Option<&HostShader>, memory: bool) -> Option<&'static str> {
    for s in [Some(vs), ps].into_iter().flatten() {
        if let Some(why) = unsupported(s, memory) {
            return Some(why);
        }
    }
    None
}

/// The thread-group size a compute container declares (`PSV0`'s runtime info).
pub fn threads_of(dxil: &[u8]) -> Option<[usize; 3]> {
    use victory_shader::{Container, FourCC};
    let container = Container::parse(dxil).ok()?;
    let part = container.part(FourCC::PSV0)?;
    // The runtime info is 48 bytes from version 2 on; the group size is its last three words.
    if u32::from_le_bytes(part.data.get(..4)?.try_into().ok()?) < 48 {
        return None;
    }
    let d = part.data.get(40..52)?;
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
    Some([n(0), n(1), n(2)]).filter(|t| t.iter().all(|&n| n > 0))
}

/// The bytes Metal counts for a mesh program's outputs, by the translator's measure
/// (`victory_shader::emit::mesh_footprint`, checked against Metal's own count).
pub(crate) fn metal_mesh_bytes(dxil: &[u8]) -> Option<u32> {
    victory_shader::emit::metal_mesh_bytes(dxil)
}

/// Whether a mesh program over Metal's output limit is made to fit (`translate_fitted`: its
/// outputs reordered, then drawn in passes). `VICTORY_MESH_FIT=0` leaves it as linked, so it is
/// refused as before; for comparing pictures.
pub fn mesh_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MESH_FIT").as_deref() != Ok("0"))
}

/// Default on for the native Metal host. The override only bypasses this
/// size guard; it does not add the missing native mesh dispatch support.
fn refuse_over_limit_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MESH_OVER_LIMIT").as_deref() != Ok("1"))
}

/// Counts of what the shader path did, and why it refused what it did.
#[derive(Default, Debug, Clone)]
pub struct ShaderStats {
    /// Pipelines made.
    pub pipelines: u64,
    /// Pipelines served from the library cache.
    pub cached: u64,
    /// Times a pipeline was not compiled within `Title::compile_wait`: its work is dropped that
    /// time and nothing is cached, so a later use picks the pipeline up.
    pub put_off: u64,
    /// Refusals, by reason, with how often.
    pub refused: Vec<(String, u64)>,
    /// Mesh source shaders warned for output storage, independently of the bounded detail list.
    mesh_limits: std::collections::HashSet<String>,
    /// Pipeline variants refused for mesh output storage.
    pub mesh_over_limit: u64,
    /// Mesh pipelines made of a program drawn in several passes to fit Metal's mesh output
    /// limit (`victory_shader::emit::MeshSplit`).
    pub mesh_split: u64,
}

impl ShaderStats {
    /// All refusals.
    pub fn refusals(&self) -> u64 {
        self.refused.iter().map(|r| r.1).sum::<u64>() + self.mesh_over_limit
    }

    fn mesh_limit(&mut self, shader: &str, bytes: u32) {
        self.mesh_over_limit += 1;
        if self.mesh_limits.insert(shader.to_owned()) {
            tracing::warn!(shader, bytes, limit = victory_shader::emit::METAL_MESH_OUTPUT_BYTES,
                "mesh outputs exceed Metal's limit; pipeline refused");
        }
    }

    fn refuse(&mut self, what: &str, reason: String) {
        let key = format!("{what}: {reason}");
        match self.refused.iter_mut().find(|r| r.0 == key) {
            Some(r) => r.1 += 1,
            None => {
                tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped");
                if self.refused.len() < 256 {
                    self.refused.push((key, 1));
                }
            }
        }
    }
}

/// The pipelines made, by the content of their DXIL (and, for graphics, their state).
pub struct Libraries<B: GraphicsBackend> {
    compute: HashMap<[u8; 32], Pipe<B>>,
    render: HashMap<[u8; 32], Pipe<B>>,
}

impl<B: GraphicsBackend> Default for Libraries<B> {
    fn default() -> Self {
        Libraries {
            compute: HashMap::new(),
            render: HashMap::new(),
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// The compute pipeline of a translated shader: from the cache when its DXIL was converted
    /// before, else converted now. [`Pipe::Refused`] (counted) when the host cannot run it.
    pub fn compute_pipe(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        // Shaders indexing the heap themselves run: the heaps are bound for compute as for render
        // (`heap_tests::a_compute_shader_loads_a_texture_by_heap_index`).
        if let Some(why) = unsupported(shader, true) {
            self.shaders.refuse(name, why.into());
            return Pipe::Refused;
        }
        let key = *blake3::hash(&shader.dxil).as_bytes();
        if let Some(p) = self.libraries.compute.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_compute(shader, name);
        if self.shaders.put_off == put_off {
            self.libraries.compute.insert(key, made.clone());
        }
        made
    }

    fn make_compute(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        let Some(threads) = threads_of(&shader.dxil) else {
            self.shaders.refuse(name, "no thread group size".into());
            return Pipe::Refused;
        };
        // Translator output carries no root signature: the argument buffer is laid out by the
        // binding the host fills it by.
        let binding = Binding { name: name.into(), ..Binding::of(shader) };
        let made = self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), self.compile_wait);
        match made {
            Ok(None) => self.put_off(),
            Ok(Some(pso)) => {
                self.shaders.pipelines += 1;
                self.host.backend.name_pipeline(&pso, name);
                Pipe::Compute(Rc::new(ComputePso {
                    pso,
                    threads,
                    binding: Some(binding),
                }))
            }
            Err(e) => {
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                Pipe::Refused
            }
        }
    }

    /// The render pipeline of a translated vertex/mesh producer, pixel shader and graphics state.
    /// A mesh producer (`HwStage::Ms`: a described mesh stage of a stream pipeline, or a guessed
    /// vertex program that exports primitives) makes a mesh pipeline, also [`Pipe::Render`].
    /// For mesh pipelines `name` identifies the source mesh, independent of the pixel pairing.
    pub fn render_pipe(
        &mut self,
        vs: &HostShader,
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        self.render_pipe_passes(vs, &[], ps, graphics, name)
    }

    /// [`render_pipe`](Self::render_pipe) of a mesh program and the further passes it is drawn
    /// in (`victory_shader::emit::translate_fitted`): one pipeline, whose mesh draws run every
    /// pass. It is refused whole if any pass is over the limit.
    pub fn render_pipe_passes(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        if std::iter::once(&vs).chain(more).any(|pass| self.refuse_mesh(pass, name)) {
            return Pipe::MeshRefused(MeshRefusal::OverLimit);
        }
        if let Some(why) = refusal(vs, ps, graphics.is_guessed() || vs.stage == victory_shader::HwStage::Ms || gfx_page_table()) {
            self.shaders.refuse(name, why.into());
            return if vs.stage == victory_shader::HwStage::Ms { Pipe::MeshRefused(MeshRefusal::NoPipeline) } else { Pipe::Refused };
        }
        let mut h = blake3::Hasher::new();
        h.update(&vs.dxil);
        h.update(ps.map_or(&[][..], |p| &p.dxil));
        h.update(format!("{graphics:?}").as_bytes());
        for pass in more {
            h.update(b"pass").update(&pass.dxil.len().to_le_bytes()).update(&pass.dxil);
        }
        // The arguments are part of the pipeline's binding.
        h.update(format!("{:?}{:?}", vs.user_data, ps.map(|p| &p.user_data)).as_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(p) = self.libraries.render.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_render(vs, more, ps, graphics, name);
        if self.shaders.put_off == put_off {
            self.libraries.render.insert(key, made.clone());
        }
        made
    }

    /// A pipeline Metal is still compiling: no pipeline this time, and the caller caches nothing.
    fn put_off(&mut self) -> Pipe<B> {
        self.shaders.put_off += 1;
        if self.shaders.put_off.is_power_of_two() {
            tracing::info!(put_off = self.shaders.put_off, "pipelines put off for their compiles so far");
        }
        Pipe::Refused
    }

    fn make_render(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        g: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        let mesh = vs.stage == victory_shader::HwStage::Ms;
        let failed = || if mesh { Pipe::MeshRefused(MeshRefusal::ConversionFailed) } else { Pipe::Refused };
        for pass in std::iter::once(&vs).chain(more).filter(|_| mesh) {
            match victory_shader::emit::metal_mesh_bytes(&pass.dxil) {
                Some(bytes) if bytes > victory_shader::emit::METAL_MESH_OUTPUT_BYTES => {
                    // A mesh can occur in many target-format variants. Warn once by source shader,
                    // but keep the refusal reason in every cached pipeline for per-dispatch counts.
                    self.shaders.mesh_limit(name, bytes);
                    return Pipe::MeshRefused(MeshRefusal::OverLimit);
                }
                None => {
                    self.shaders.refuse(name, "mesh output footprint is unknown".into());
                    return failed();
                }
                _ => {}
            }
        }
        let mut rect_strip = false;
        let (attributes, streams) = if mesh { (Vec::new(), Vec::new()) } else {
            let Some(reads) = state::vertex_inputs(&vs.dxil) else {
                self.shaders.refuse(name, "no input signature".into());
                return failed();
            };
            rect_strip = !g.is_guessed() && state::rect_strip(&reads);
            if rect_strip && !rect_stage_in() {
                self.shaders.refuse(name, "translation: rectangle output expansion of stage-in vertex attributes is not supported (VICTORY_RECT_STAGE_IN=0)".into());
                return failed();
            }
            // A rectangle is an instance of the strip, so nothing else can step by instance.
            if rect_strip && g.inputs().iter().any(|e| e.per_instance) {
                self.shaders.refuse(name, "a rectangle list with per-instance vertex attributes".into());
                return failed();
            }
            let Some((mut attributes, streams)) = g.vertex_layout(&reads) else {
                self.shaders
                    .refuse(name, "the vertex shader reads an input the layout lacks".into());
                return failed();
            };
            // A system value ahead of the attributes takes an attribute number: described as the
            // attribute after it, which the converter's function ignores.
            for at in state::system_gaps(&vs.dxil) {
                if let Some(next) = attributes.get(at).copied() {
                    attributes.insert(at, next);
                }
            }
            (attributes, streams)
        };
        // Resolve colour and depth formats, reporting unknown formats as refusals.
        let (color, depth) = match (g.color_formats(), g.depth_format()) {
            (Ok(c), Ok(d)) => (c, d),
            (Err(dxgi), _) => {
                self.shaders
                    .refuse(name, format!("unknown target format {}", dxgi));
                return failed();
            }
            (_, Err(dxgi)) => {
                self.shaders
                    .refuse(name, format!("unknown depth format {}", dxgi));
                return failed();
            }
        };
        if g.samples > 1 {
            self.shaders.refuse(name, "multisampled targets".into());
            return failed();
        }
        let color_state = g.color_state();
        // A pixel shader with one output more than there are targets feeds target 0's second
        // blend source; the converter must be told, or Metal refuses the pipeline.
        let targets = ps.map_or_else(Vec::new, |p| state::pixel_targets(&p.dxil));
        let dual_source = state::dual_source(color.len(), &targets, &color_state);
        if env_set!("VICTORY_TRACE_PIPES") {
            tracing::info!(name, stencil = ?g.stencil(), depth = ?g.depth_test(), ?color_state, rect_strip, page_table = vs.memory || ps.is_some_and(|p| p.memory), "guessed pipeline state");
        }
        let ps_full = ps.map(|ps| Binding { name: name.into(), ..Binding::of(ps) });
        let mut vs_binding = Binding { name: name.into(), ..Binding::of(vs) };
        if let Some(p) = &ps_full {
            vs_binding.typed_buffers |= p.typed_buffers;
            vs_binding.heap_typed_buffers |= p.heap_typed_buffers;
            vs_binding.ps_heap_access = Some(p.heap_access.clone());
        }
        // As for compute: without the host's layout the converter makes the user-data block a
        // root CBV (a pointer), while the host writes its dwords inline, so the shader reads its
        // user data (descriptor table offsets, root constants) from address 0.
        let vs_layout = vs_binding.layout();
        let ps_layout = ps_full.as_ref().and_then(Binding::layout);
        let ps_binding = ps_full
            .filter(|b| b.memory || b.view_addresses || b.dwords > 0 || !b.views.is_empty());
        let more_dxil: Vec<Vec<u8>> = more.iter().map(|pass| pass.dxil.clone()).collect();
        let desc = RenderPipelineDesc {
            vs: if mesh { &[] } else { &vs.dxil },
            mesh: mesh.then_some(MeshPipelineDesc { mesh: &vs.dxil, layout: vs_layout.as_ref(), amplification: None, amplification_layout: None, more: &more_dxil }),
            ps: ps.map(|p| &p.dxil[..]),
            vs_layout: vs_layout.as_ref(),
            ps_layout: ps_layout.as_ref(),
            attributes: &attributes,
            streams: &streams,
            color: &color,
            depth,
            depth_test: depth.and(g.depth_test()),
            cull: g.cull(),
            color_state: &color_state,
            dual_source,
            stencil: depth.and(g.stencil()),
            raster: g.raster(),
        };
        match self.host.backend.create_render_pipeline_within(&desc, self.compile_wait) {
            Ok(None) => self.put_off(),
            Ok(Some(p)) => {
                self.shaders.pipelines += 1;
                self.shaders.mesh_split += u64::from(!more.is_empty());
                self.host.backend.name_render_pipeline(&p, name);
                Pipe::Render(Rc::new(p), Some(Rc::new(Binding {
                    ps: ps_binding.map(Rc::new),
                    rect_strip,
                    ..vs_binding
                })))
            }
            Err(e) => {
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                failed()
            }
        }
    }

    /// Refuse before converting any stages of an over-limit mesh pipeline.
    pub(crate) fn refuse_mesh(&mut self, shader: &HostShader, name: &str) -> bool {
        if shader.stage == victory_shader::HwStage::Ms
            && refuse_over_limit_mesh()
            && let Some(bytes) = metal_mesh_bytes(&shader.dxil)
            && bytes > victory_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            // What is left after `translate_fitted`: outputs too large for its passes, the
            // fitting switched off, or a guessed pipeline's mesh-style vertex program.
            self.shaders.refuse(name, format!(
                "mesh outputs {bytes} bytes exceed Metal's 32,768-byte limit{} (VICTORY_MESH_OVER_LIMIT=1 bypasses this guard)",
                if mesh_fit() { "" } else { " and VICTORY_MESH_FIT=0 leaves them as they are" }
            ));
            return true;
        }
        false
    }

    /// A translation that failed, counted.
    pub fn refused_translation(&mut self, name: &str, reason: String) {
        self.shaders.refuse(name, format!("translation: {reason}"));
    }

    /// A pipeline compile that ended in `error`: if Metal's compiler died on it rather than
    /// refusing a shader the host cannot run, the frame spends the rest of its pipeline budget
    /// (`glue::compile_failed`), so the frame's other new pipelines are put off instead of each
    /// waiting about a second for a compiler that crashes (issue #181).
    #[cfg(target_os = "macos")]
    pub(crate) fn compile_failed(&mut self, name: &str, error: &str) {
        super::glue::compile_failed(name, error);
    }
}

#[cfg(test)]
mod builder_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn builder_switch_requires_exact_opt_in() {
        assert!(!builder_requested(None));
        for value in ["", "0", "true", "yes", "01", "1 ", " 1", "2"] {
            assert!(!builder_requested(Some(OsStr::new(value))), "{value:?}");
        }
        assert!(builder_requested(Some(OsStr::new("1"))));
    }

    // Run this in separate processes with the variable absent and set to 1. No process-wide
    // environment mutation races the prewarm workers or other tests.
    #[test]
    fn builder_switch_and_traversal_options_agree() {
        let runs = builder_requested(std::env::var_os("VICTORY_BVH_BUILDER").as_deref());
        assert_eq!(builder_runs(), runs);
        assert_eq!(options().bvh_no_hit, !runs);
    }

    #[test]
    fn compile_omission_requires_builder_to_be_permanently_disabled() {
        use CompileOmission::*;
        // Agree with the process-immutable builder switch: when it already runs, omit nothing.
        if builder_runs() {
            assert_eq!(compile_omission(true, 0), None);
            assert_eq!(compile_omission(false, 1), None);
            return;
        }
        assert_eq!(compile_omission(true, 0), Some(BuilderDisabled));
        assert_eq!(compile_omission(false, 1), Some(RayPassSkipped));
        assert_eq!(compile_omission(false, 0), None);
        assert_eq!(compile_omission(true, 1), Some(BuilderDisabled));
    }
}
