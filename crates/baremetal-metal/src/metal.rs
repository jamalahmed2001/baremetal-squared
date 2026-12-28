//! `ComputeBackend` on Metal: `MTLCommandQueue`s, `MTLSharedEvent` fences, DXIL through the Metal
//! Shader Converter, dispatch with a top-level argument buffer at slot 2 over zero-copy memory.

use crate::backend::{ComputeBackend, RootLayout, Submission};
use crate::msc::Msc;
use crate::resources::GraphicsBackend;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static EVICTED_GEN: AtomicU64 = AtomicU64::new(0);
static FRAME_EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn evicted_gen() -> u64 {
    EVICTED_GEN.load(Ordering::Relaxed)
}

#[inline]
pub fn note_frame_boundary() {
    FRAME_EPOCH.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn frame_epoch() -> u64 {
    FRAME_EPOCH.load(Ordering::Relaxed)
}

/// Max distinct child `MTLTexture` views (`parentTexture().is_some()`) tracked per root texture
/// so `resolve_tex_resource_barrier_plan` can list every aliasing view under `unbounded_textures`.
/// Exceeding this cap transitions to `ChildViews::Overflow` (fail closed to full scope barrier).
pub(crate) const MAX_TRACKED_CHILD_VIEWS: usize = 64;

enum ChildViews {
    Tracked(Vec<crate::gfx::Res>),
    Overflow,
}

struct AliveState {
    alive: std::sync::Arc<AtomicBool>,
    /// Bounded set of every child `MTLTexture` view (`parentTexture().is_some()`) created on this
    /// root texture. Lets `resolve_tex_resource_barrier_plan` invalidate AGX view caches for every
    /// aliasing child view under `unbounded_textures`, failing closed on `Overflow`.
    child_views: std::cell::RefCell<ChildViews>,
}

/// Liveness token shared between a root `Texture`/`Buffer` and descriptor-heap / Metal 4 sticky
/// residency. Dropping the owning resource marks it dead and bumps `EVICTED_GEN` so sets reclaim it.
#[derive(Clone)]
pub(crate) struct Alive(std::rc::Rc<AliveState>);

impl Alive {
    pub(crate) fn new() -> Self {
        Self(std::rc::Rc::new(AliveState {
            alive: std::sync::Arc::new(AtomicBool::new(true)),
            child_views: std::cell::RefCell::new(ChildViews::Tracked(Vec::new())),
        }))
    }

    /// Inert token for transient snapshots/scratch objects never tracked in a descriptor heap:
    /// `mark_dead()` sees `false` and never increments `EVICTED_GEN`. Fails closed on
    /// `child_views` (`Overflow`) so untracked objects never claim complete child-view tracking.
    pub(crate) fn inert() -> Self {
        Self(std::rc::Rc::new(AliveState {
            alive: std::sync::Arc::new(AtomicBool::new(false)),
            child_views: std::cell::RefCell::new(ChildViews::Overflow),
        }))
    }

    #[inline]
    pub(crate) fn is_alive(&self) -> bool {
        self.0.alive.load(Ordering::Acquire)
    }

    /// Returns a `Send + Sync` liveness handle for cross-thread Metal 4 residency pruning, or
    /// `None` if this token is inert or already dead.
    #[inline]
    pub(crate) fn live_flag(&self) -> Option<std::sync::Arc<AtomicBool>> {
        self.is_alive().then(|| std::sync::Arc::clone(&self.0.alive))
    }

    pub(crate) fn mark_dead(&self) {
        if self.0.alive.swap(false, Ordering::AcqRel) {
            EVICTED_GEN.fetch_add(1, Ordering::Relaxed);
            // Release retained child views immediately when the owning root texture dies.
            *self.0.child_views.borrow_mut() = ChildViews::Overflow;
        }
    }

    /// Record a child `MTLTexture` view (`parentTexture().is_some()`) on this root texture.
    pub(crate) fn register_child_view(&self, view: &ProtocolObject<dyn MTLTexture>) {
        if !self.is_alive() {
            return;
        }
        let mut guard = self.0.child_views.borrow_mut();
        let ChildViews::Tracked(views) = &mut *guard else {
            return;
        };
        let ptr = (view as *const ProtocolObject<dyn MTLTexture>).cast::<()>() as usize;
        if views.iter().any(|r| {
            (Retained::as_ptr(r) as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize
                == ptr
        }) {
            return;
        }
        if views.len() >= MAX_TRACKED_CHILD_VIEWS {
            *guard = ChildViews::Overflow;
            return;
        }
        let res: crate::gfx::Res = ProtocolObject::from_ref(view).retain();
        views.push(res);
    }

    /// Force fail-closed overflow state when child-view completeness cannot be proven.
    #[cfg(test)]
    pub(crate) fn mark_child_views_overflow(&self) {
        *self.0.child_views.borrow_mut() = ChildViews::Overflow;
    }

    /// Visit every tracked child view of this root texture; returns `false` (fail closed) on
    /// dead/inert/overflowed roots or if `visit` returns `false`.
    pub(crate) fn for_each_tracked_child_view(
        &self,
        mut visit: impl FnMut(crate::gfx::Res) -> bool,
    ) -> bool {
        if !self.is_alive() {
            return false;
        }
        let guard = self.0.child_views.borrow();
        let ChildViews::Tracked(views) = &*guard else {
            return false;
        };
        for r in views {
            if !visit(r.clone()) {
                return false;
            }
        }
        true
    }
}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

pub struct Metal {
    pub(crate) dev: Dev,
    /// Opened at creation when installed; shader compilation reports the error if absent.
    pub(crate) msc: Result<std::sync::Arc<Msc>, String>,
    /// Heap residency by `MTLResidencySet` (macOS 15+); off = `useResource` per encoder.
    pub(crate) residency_sets: bool,
    /// The title's pool buffers in one set on every queue too (`BAREMETAL_METAL_RESIDENCY_SETS=1`);
    /// off = named by the encoders that use them.
    pub(crate) pool_sets: bool,
    /// The set of the title's pool buffers, made when the first one is.
    pub(crate) pool_set: std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLResidencySet>>>>,
    /// Allocation pointers currently resident in `pool_set` (O(1) dedup for Metal 4 `extra_set`).
    pub(crate) pool_set_ids:
        std::cell::RefCell<std::sync::Arc<baremetal_core::fast_hash::HashSet<usize>>>,
    /// What the encoders did to make buffers resident, for the tests and the frame line.
    pub(crate) counts: std::cell::Cell<ResidencyCounts>,
    /// Compiled pipelines kept across runs, opened at the first pipeline (when the cache folder is set).
    pub(crate) archive: std::cell::OnceCell<Option<std::sync::Arc<crate::archive::Archive>>>,
    /// Compute pipelines being made on threads of their own (`create_compute_pipeline_within`),
    /// by their DXIL and layout.
    compiling: Compiling<Result<ComputeState, String>>,
    /// As `compiling`, the render and mesh pipelines (`create_render_pipeline_within`).
    pub(crate) compiling_render: Compiling<Result<crate::gfx::CompiledRender, String>>,
    /// `BAREMETAL_TRACE_GPU_FAILS`: label command buffers and encoders, report failures with them.
    pub(crate) trace_fails: bool,
    /// Whether traced command buffers are also made with encoder execution status: not with
    /// `BAREMETAL_TRACE_GPU_FAILS=names`, which keeps the labels and reports without changing how
    /// the GPU runs the work (the status option hid a hang that untraced runs showed).
    pub(crate) encoder_status: bool,
    /// An explicit command-buffer pass limit, including 0 for no limit.
    pub(crate) passes_per_buffer: Option<usize>,
    /// `BAREMETAL_HAZARD_UNTRACKED=1`: Untracked buffers/textures + barrier-only fence waves.
    pub(crate) hazard_untracked: bool,
    /// `BAREMETAL_INLINE_COMPUTE_FILLS=1`: tiny fill-only blits between compute passes stay inside
    /// the open compute encoder (avoids blit↔compute drains on WriteBufferImmediate breadcrumbs).
    pub(crate) inline_compute_fills: bool,
    /// Built-in fill kernel for [`Self::inline_compute_fills`], compiled once on first use.
    pub(crate) inline_fill_pso:
        std::cell::OnceCell<Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>>,
    /// Tests: compute / blit command encoders opened by `submit_passes`.
    #[cfg(test)]
    pub(crate) test_encode_counts: std::cell::Cell<(u64, u64)>,
    frame_overlap: bool,
    /// `BAREMETAL_METAL_REQUEST_RESIDENCY=1`: each heap's set asks to stay resident between the
    /// command buffers that use it (`requestResidency` after each commit), instead of being made
    /// resident again for each one.
    pub(crate) request_residency: bool,
    /// `BAREMETAL_METAL_RESIDENCY_DETACH=1`: pool set stays off the queue; request residency after
    /// each of its commits. Attached sets make every submission require the whole set, so the
    /// driver frees wired memory once wired+required passes its limit. Off by default.
    pub(crate) residency_detach: bool,
    /// Command buffers `submit_passes` committed.
    pub(crate) committed: std::cell::Cell<u64>,
    /// Pipeline state pointer to name, kept only when tracing.
    pub(crate) trace_enc: std::cell::RefCell<Vec<String>>,
    /// Tracing: the gate buffers of the indirect dispatches encoded since the last commit.
    pub(crate) trace_args: std::cell::RefCell<Vec<(String, usize, usize)>>,
    pub(crate) ambient: std::cell::RefCell<crate::gfx::ambient::Ambient>,
    /// `BAREMETAL_UPSCALER=9-check`'s MetalFX candidates (#745).
    pub(crate) metalfx: std::cell::RefCell<crate::gfx::metalfx_check::Check>,
    /// `BAREMETAL_UPSCALER=9`'s MetalFX scaler (#745).
    pub(crate) metalfx_upscale: std::cell::RefCell<crate::gfx::metalfx_upscale::Upscale>,
    /// Whether `encode_upscale` should snapshot real depth/motion/metadata for frame interpolation.
    pub(crate) interp_capture: std::cell::Cell<bool>,
    /// Completion-owned depth/motion snapshot ring feeding `present_interp`.
    pub(crate) interp_inputs: std::cell::RefCell<crate::present_interp::InterpInputsCapture>,
    /// `BAREMETAL_BVH_METAL_AS=1|check` acceleration-structure cache (#745 E3.1).
    pub(crate) bvh_metal: std::cell::RefCell<crate::bvh_metal::BvhMetalCache>,
    pub(crate) pipe_names: std::cell::RefCell<std::collections::HashMap<usize, String>>,
    /// `BAREMETAL_PASS_TIMING=1`: GPU time per pass (`pass_timing.rs`).
    pub(crate) pass_timing: Option<crate::pass_timing::PassTiming>,
    /// The sample buffer of the command buffer `submit_passes` is encoding, when timed.
    pub(crate) samples: std::cell::RefCell<Option<crate::pass_timing::Samples>>,
    /// The kernel that gates `ExecuteIndirect` records by a count (`gfx.rs`), made at first use.
    pub(crate) gate:
        std::cell::OnceCell<Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>>,
    /// The kernel that gates a render pass's records at once (`Metal::encode_gates`).
    pub(crate) gates:
        std::cell::OnceCell<Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>>,
    pub(crate) guest: crate::gfx::guest::Translator,
    /// Gate dispatches encoded so far ([`Self::gate_dispatches`]).
    pub(crate) gate_dispatches: std::sync::Arc<AtomicU64>,
    /// `BAREMETAL_TRACE_GATE=1`: the gates of dispatch records also keep, in this shared buffer, the
    /// largest record each let run and each stopped (`gfx.rs`, `GATE`), logged once a second.
    #[allow(clippy::type_complexity)]
    pub(crate) gate_stats: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, std::cell::Cell<f64>)>,
    /// `BAREMETAL_TRACE_GATE=1`: the dispatches encoded since the last commit (`gfx.rs`, `CB_PIPES`).
    pub(crate) cb_pipes: std::cell::RefCell<Vec<crate::gfx::CbDispatch>>,
    /// `BAREMETAL_TRACE_GATE=1`: what the host said each fill about to be encoded writes, by the
    /// fill's pointer (`ComputeBackend::note_fill`), and the fills encoded since the last commit.
    pub(crate) fill_notes: std::cell::RefCell<std::collections::HashMap<usize, String>>,
    pub(crate) cb_fills: std::cell::RefCell<Vec<String>>,
    /// What heaps let go (resources, views, and dropped heaps), kept until the command buffers
    /// made before have finished, with the work mark then (`gfx.rs`, `Metal::keep_until_done`).
    pub(crate) kept_until_done: crate::gfx::KeptQueue,
    pub(crate) compute_pool_ranges: crate::gfx::compute_dependencies::PoolRanges,
    /// Every sampler made, by descriptor: a heap entry holds only the sampler's ID, which Metal
    /// hands to a new sampler once the old one is freed. Few distinct descriptors exist.
    #[allow(clippy::type_complexity)]
    pub(crate) samplers: std::cell::RefCell<
        Vec<(crate::resources::SamplerDesc, Retained<ProtocolObject<dyn MTLSamplerState>>)>,
    >,
    /// The depth-stencil state of a default descriptor, bound by a render encoder when a draw
    /// without one follows a draw with one (`gfx.rs`): made here, so encoding allocates none.
    pub(crate) default_depth: crate::gfx::DepthState,
    /// `BAREMETAL_TEXBUF_WINDOW=1`: read-only typed views that start in the same window of 256
    /// elements share one texture buffer (`write_typed_buffer`).
    pub(crate) texbuf_window: bool,
    /// Cached `minimumTextureBufferAlignmentForPixelFormat` per `MTLPixelFormat` id (`< 256`).
    pub(crate) texbuf_alignments: Box<[std::cell::Cell<u16>; 256]>,
    /// Opt-in Metal 4 path (`BAREMETAL_METAL4=1`); fail-closed after one create warning.
    pub(crate) mtl4: crate::mtl4::Mtl4State,
    /// Reusable staging byte buffer for [`Metal::encode_gates_into`].
    pub(crate) gate_table_scratch: std::cell::RefCell<Vec<u8>>,
    /// Reusable per-call buffer-pointer dedup set for [`Metal::encode_gates_into`].
    pub(crate) gate_used_scratch: std::cell::RefCell<baremetal_core::fast_hash::HashSet<usize>>,
    /// Ring-buffer suballocator for gated indirect output records (`gate_buffer`).
    pub(crate) gate_ring: std::cell::RefCell<crate::gfx::BufferRing>,
    /// Ring-buffer suballocator for >4 KiB gate descriptor tables (`encode_gates_into`).
    pub(crate) gate_table_ring: std::cell::RefCell<crate::gfx::BufferRing>,
    /// Cached rectangular-clear scratch textures keyed by `(mtl_format, next_pow2(w), next_pow2(h))`.
    pub(crate) clear_rect_scratch: std::cell::RefCell<
        baremetal_core::fast_hash::HashMap<(usize, usize, usize), crate::gfx::Texture>,
    >,
    /// Persistent per-worker scratch, ring allocators, and fence pools for parallel Metal encoding.
    pub(crate) encode_workers: std::cell::RefCell<crate::encode_parallel::EncodeWorkerPool>,
    /// Reusable per-pass scratch for compute buffer-hazard planning (`compute_hazards::plan_pass`).
    pub(crate) hazard_scratch: std::cell::RefCell<crate::gfx::compute_hazards::PlanScratch>,
    /// `BAREMETAL_SIDE_QUEUE` (#745 C5.1): the programs (hex hashes, lower case) whose compute
    /// passes run on a second queue of the submitting queue until the next barrier.
    pub(crate) side_programs: Vec<String>,
    /// `BAREMETAL_SIDE_QUEUE_MIN` (#745 C5.1): when > 0, async-encode compute passes with at least
    /// this many active dispatches (and a next-in-wave follower) run on a second Metal queue.
    pub(crate) side_min_dispatches: usize,
    /// The second queue of each queue that moved a pass there, by the first queue's pointer.
    pub(crate) sides: std::cell::RefCell<std::collections::HashMap<usize, crate::gfx::Side>>,
    /// `BAREMETAL_QUEUE_FENCE_ORDER=1`: consecutive command buffers on an ordered queue are chained
    /// with one persistent `MTLFence` instead of a full `MTLSharedEvent` pipeline drain.
    pub(crate) queue_fence_order: bool,
    /// Compute passes moved to a second queue so far (sync `BAREMETAL_SIDE_QUEUE` path).
    pub(crate) side_moves: std::cell::Cell<u64>,
    /// Compute passes moved by the async encode worker (`BAREMETAL_SIDE_QUEUE_MIN`).
    pub(crate) side_async_moves: std::sync::Arc<AtomicU64>,
    /// Latched `true` once any buffer-backed 2D texture is created via `create_texture_over_memory`.
    /// Lets `compute_hazards` skip the bindless `unbounded_textures` buffer-backed-2D-texture bailout
    /// while no such texture exists on this device.
    has_buffer_backed_2d_textures: AtomicBool,
}

/// `BAREMETAL_TEXBUF_WINDOW` as asked, but off (with a log line) when the converter does not
/// convert typed buffers with unaligned-typed support (`BAREMETAL_MSC_UNALIGNED_TYPED=0`, or a
/// converter without the symbol): the shader would then ignore the element offset the shared
/// texture relies on, and read the wrong elements of almost every typed view.
fn texbuf_window_on(asked: bool, unaligned_typed: bool) -> bool {
    if asked && !unaligned_typed {
        tracing::warn!("BAREMETAL_TEXBUF_WINDOW is off: the converter has no unaligned typed buffers (MSC_UNALIGNED_TYPED)");
    }
    asked && unaligned_typed
}

fn pass_limit(explicit: Option<usize>, overlap: bool, passes: usize) -> usize {
    explicit.unwrap_or_else(|| {
        // One extra commit at most. Keep short submissions batched (#23).
        if overlap && passes >= 16 { passes.div_ceil(2) } else { 0 }
    })
}

/// `BAREMETAL_SIDE_QUEUE`: the hex hashes listed, lower case; none when unset or empty.
fn side_programs() -> Vec<String> {
    let Ok(raw) = std::env::var("BAREMETAL_SIDE_QUEUE") else {
        return Vec::new();
    };
    let list: Vec<String> = raw
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(|h| h.trim().trim_start_matches("0x").to_ascii_lowercase())
        .filter(|h| h.len() >= 8 && h.chars().all(|c| c.is_ascii_hexdigit()))
        .collect();
    if !list.is_empty() {
        tracing::info!(programs = ?list, "metal: compute passes of these programs run on a second queue until the next barrier (BAREMETAL_SIDE_QUEUE)");
    } else if !raw.trim().is_empty() {
        tracing::warn!(value = %raw, "BAREMETAL_SIDE_QUEUE names no hex hash of 8 or more digits: off");
    }
    list
}

/// `BAREMETAL_SIDE_QUEUE_MIN`: active-dispatch count threshold; 0 when unset or not a positive integer.
fn side_min_dispatches() -> usize {
    let Ok(raw) = std::env::var("BAREMETAL_SIDE_QUEUE_MIN") else {
        return 0;
    };
    match raw.trim().parse::<usize>() {
        Ok(n) if n > 0 => {
            tracing::info!(
                min = n,
                "metal: compute passes with >= N active dispatches run on a second queue until the next barrier (BAREMETAL_SIDE_QUEUE_MIN)"
            );
            n
        }
        _ => 0,
    }
}

/// Send-safe second-queue objects for the async encode worker (`BAREMETAL_SIDE_QUEUE_MIN`).
#[allow(dead_code)]
pub(crate) struct SideQueueBundle {
    pub(crate) queue: crate::encode_parallel::SendObj<dyn MTLCommandQueue>,
    pub(crate) go: crate::encode_parallel::SendObj<dyn MTLSharedEvent>,
    pub(crate) done: crate::encode_parallel::SendObj<dyn MTLSharedEvent>,
}

#[test]
fn frame_overlap_splits_only_long_submissions_once() {
    assert_eq!(pass_limit(None, false, 32), 0);
    assert_eq!(pass_limit(None, true, 15), 0);
    assert_eq!(pass_limit(None, true, 16), 8);
    assert_eq!(pass_limit(None, true, 17), 9);
    assert_eq!(pass_limit(Some(0), true, 32), 0);
    assert_eq!(pass_limit(Some(4), true, 32), 4);
}

type ComputeState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
/// Pipelines a `pipeline-compile` thread is making or has made, by what they are made of.
pub(crate) type Compiling<T> =
    std::cell::RefCell<std::collections::HashMap<[u8; 32], (std::sync::mpsc::Receiver<crate::archive::Sendable<T>>, std::sync::Arc<CompileDone>)>>;

/// Seconds since the first `Metal::new` (about process start), for the failure trace.
pub(crate) fn since_start() -> f64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// `BAREMETAL_TRACE_RESIDENCY=1`: times residency-set calls and command buffer commits. Each call over
/// 50 ms is logged at once; once a second a summary gives count, total and longest per kind, with
/// the bytes and allocations of the last set seen. Lines up the host's calls with wired memory (#79).
pub(crate) fn residency_timed<R>(
    what: &'static str,
    set: Option<&ProtocolObject<dyn MTLResidencySet>>,
    f: impl FnOnce() -> R,
) -> R {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[allow(clippy::type_complexity)]
    static SUM: Mutex<(f64, BTreeMap<&'static str, (u64, f64, f64)>, u64, usize)> = Mutex::new((0.0, BTreeMap::new(), 0, 0));
    if !*ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_TRACE_RESIDENCY")) {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let size = set.map(|s| (s.allocatedSize(), s.allocationCount()));
    if ms > 50.0 {
        tracing::warn!(what, ms, t = since_start(), set_mb = size.map(|s| s.0 >> 20), allocations = size.map(|s| s.1), "residency: slow call");
    }
    let mut g = SUM.lock().unwrap();
    let e = g.1.entry(what).or_default();
    e.0 += 1;
    e.1 += ms;
    e.2 = e.2.max(ms);
    if let Some((b, n)) = size {
        (g.2, g.3) = (b, n);
    }
    let now = since_start();
    if now - g.0 >= 1.0 {
        let kinds = g.1.iter().map(|(k, (n, tot, max))| format!("{k} {n}x {tot:.0}/{max:.0}ms")).collect::<Vec<_>>().join(", ");
        tracing::info!(t = now, set_mb = g.2 >> 20, allocations = g.3, "residency: last {:.1} s: {kinds}", now - g.0);
        g.0 = now;
        g.1.clear();
    }
    r
}

/// Counters of residency work.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ResidencyCounts {
    /// Descriptor entries actually written (identical entries do not count).
    pub entry_writes: u64,
    /// Heap-set `addAllocation` calls, including the heap buffer at creation.
    pub set_adds: u64,
    /// Heap-set `removeAllocation` calls (excludes Drop's `removeAllAllocations`).
    pub set_removes: u64,
    /// `useResource` calls on title buffers (compute, render and blit encoders).
    pub use_resource: u64,
    /// Resources named to encoders for descriptor heaps without sets.
    pub heap_resources: u64,
    /// The most entries naming a resource, and the most distinct allocations they name, seen in
    /// one heap named to an encoder.
    pub heap_entries: u64,
    pub heap_allocations: u64,
    /// The most bytes one heap's set held when it was committed (the heap buffer and everything
    /// its entries name: resident while a command buffer that uses the heap runs).
    pub heap_set_bytes: u64,
    /// Buffers added to the pool set.
    pub added: u64,
    /// Queues the pool set was added to.
    pub queues: u64,
    /// `requestResidency` calls on heaps' sets (`BAREMETAL_METAL_REQUEST_RESIDENCY`).
    pub requests: u64,
}

impl Metal {
    /// Whether residency sets are in use (macOS 15 and later, unless switched off).
    pub fn residency_sets(&self) -> bool {
        self.residency_sets
    }

    /// How many dispatches have gated `ExecuteIndirect` records so far: one for each record of a
    /// compute pass, one for all the records of a render pass.
    pub fn gate_dispatches(&self) -> u64 {
        self.gate_dispatches.load(Ordering::Relaxed)
    }

    pub fn residency_counts(&self) -> ResidencyCounts {
        self.counts.get()
    }

    pub(crate) fn count(&self, f: impl FnOnce(&mut ResidencyCounts)) {
        let mut c = self.counts.get();
        f(&mut c);
        self.counts.set(c);
    }

    #[inline]
    pub(crate) fn has_buffer_backed_2d_textures(&self) -> bool {
        self.has_buffer_backed_2d_textures.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn note_buffer_backed_2d_texture(&self) {
        self.has_buffer_backed_2d_textures.store(true, Ordering::Release);
    }
}

/// Metal command queues this process made ([`queue_made`]).
static QUEUES: AtomicU64 = AtomicU64::new(0);

/// Command queues made in this process so far. The run that hung a 16 GB Mac's GPU (#20) was a
/// test binary that had made 80 queues within half a second.
pub fn queues_made() -> u64 {
    QUEUES.load(Ordering::Relaxed)
}

/// Counts one command queue made; from 64 on, warns at each power of two, since a game run makes
/// a handful and only parallel tests have come near 80.
pub(crate) fn queue_made() {
    let n = QUEUES.fetch_add(1, Ordering::Relaxed) + 1;
    if n >= 64 && n.is_power_of_two() {
        tracing::warn!(queues = n, "Metal command queues made in this process");
    }
}

pub struct Queue(
    pub(crate) Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Whether the host orders its work: residency sets are in use (the heaps' own, and the
    /// pool's once it was added to the queue).
    pub(crate) std::cell::Cell<bool>,
    /// With sets, encoders no longer name what they reach through a heap or by address, and
    /// Metal's hazard tracking cannot see those accesses: command buffers wait for the one before
    /// through this event (and encoders within one through a fence), counted by `.3`.
    /// A shared event, so that a command buffer the GPU fails can still be paid on the CPU.
    /// Without sets it counts only submissions that held their signals behind fills Metal would
    /// not re-encode, which the CPU pays (`submit_passes`, #478).
    /// `.3` is strictly monotonic (`MTLSharedEvent` never rewinds); never reset it to 0.
    pub(crate) Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub(crate) std::cell::Cell<u64>,
    /// Persistent pool of `MTLFence`s reused across command buffers on this ordered queue.
    pub(crate) std::cell::RefCell<Vec<Retained<ProtocolObject<dyn MTLFence>>>>,
    /// Opt-in Metal 4 queue (`BAREMETAL_METAL4=1`); created lazily on first use.
    pub(crate) std::cell::RefCell<Option<crate::mtl4::Mtl4Queue>>,
    /// Last command buffer on this queue ended with a render-only order-fence update
    /// (`BAREMETAL_CB_CARRY`): the next buffer may wait for that fence only before fragment.
    pub(crate) std::cell::Cell<bool>,
    /// Persistent queue-wide `MTLFence` for `BAREMETAL_QUEUE_FENCE_ORDER` (lazy).
    pub(crate) std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLFence>>>>,
    /// Whether `.7` was updated by a prior fence-ordered command buffer on this queue.
    pub(crate) std::cell::Cell<bool>,
    /// Highest `.3` value already waited on by a fence-ordered CB (`event_drained_seq`).
    pub(crate) std::cell::Cell<u64>,
    /// Monotonic count of committed submissions on this queue (for QFO `queue_commit_progress`).
    pub(crate) std::cell::Cell<u64>,
    /// Monotonic epoch bumped on every Metal 3 submission path on this queue so `Mtl4Queue`
    /// never mistakes an intervening Metal 3 submit (even 0-pass/elided) for `same_mtl4_prev`.
    pub(crate) std::cell::Cell<u64>,
);

impl Queue {
    /// Clears the cross-CB render-only carry (`BAREMETAL_CB_CARRY`) after a present/copy/non-render submit.
    pub fn clear_last_enc_render(&self) {
        self.6.set(false);
    }

    pub(crate) fn last_enc_render(&self) -> bool {
        self.6.get()
    }

    pub(crate) fn set_last_enc_render(&self, render_only: bool) {
        self.6.set(render_only);
    }

    /// Lazily creates the persistent queue-wide fence used by `BAREMETAL_QUEUE_FENCE_ORDER`.
    pub(crate) fn queue_fence(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<Retained<ProtocolObject<dyn MTLFence>>> {
        let mut slot = self.7.borrow_mut();
        if slot.is_none() {
            *slot = dev.newFence();
        }
        slot.clone()
    }

    pub(crate) fn fence_started(&self) -> bool {
        self.8.get()
    }

    /// Coordinator may set `true` when enqueueing a fence-ordered async CB (before the worker finishes).
    pub(crate) fn set_fence_started(&self, started: bool) {
        self.8.set(started);
    }

    /// Drops the persistent fence slot after a queue recovery/reset so the next submit allocates fresh.
    pub(crate) fn reset_queue_fence(&self) {
        *self.7.borrow_mut() = None;
        self.8.set(false);
        self.6.set(false);
    }

    /// Shared-event sequence still owed before fence-ordered work (0 once drained through `.9`).
    #[inline]
    pub(crate) fn pending_event_seq(&self) -> u64 {
        let s = self.3.get();
        if s > self.9.get() { s } else { 0 }
    }

    /// Records that fence-ordered work has waited through `seq` on `.2` (does not rewind `.3`).
    #[inline]
    pub(crate) fn mark_event_drained(&self, seq: u64) {
        self.9.set(self.9.get().max(seq));
    }

    /// Allocates the next strictly monotonic shared-event sequence value on `.3`.
    #[inline]
    pub(crate) fn next_event_seq(&self) -> u64 {
        let n = self.3.get() + 1;
        self.3.set(n);
        n
    }

    /// Records one committed submission on this queue for QFO per-queue commit progress.
    #[inline]
    pub(crate) fn note_submitted(&self) {
        self.10.set(self.10.get().wrapping_add(1));
    }

    #[inline]
    pub(crate) fn submitted_count(&self) -> u64 {
        self.10.get()
    }

    #[inline]
    pub(crate) fn m3_submit_epoch(&self) -> u64 {
        self.11.get()
    }

    #[inline]
    pub(crate) fn bump_m3_submit_epoch(&self) {
        self.11.set(self.11.get().wrapping_add(1));
    }

    /// Number of committed command buffers on this queue not yet completed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn in_flight_cbs(&self) -> u64 {
        if self.fence_started() {
            let queue_id = Retained::as_ptr(&self.0) as *const u8 as usize;
            crate::gfx::queue_flights_in_flight(queue_id)
                .saturating_add(crate::gfx::async_encode::queued_for_queue(queue_id))
        } else if self.1.get()
            || (crate::mtl4::mtl4_enabled()
                && self.5.borrow().is_some()
                && self.3.get() > 0)
        {
            self.3.get().saturating_sub(self.2.signaledValue())
        } else {
            let queue_id = Retained::as_ptr(&self.0) as *const u8 as usize;
            crate::gfx::queue_flights_in_flight(queue_id)
                .saturating_add(crate::gfx::async_encode::queued_for_queue(queue_id))
        }
    }

    /// Block until every command buffer already committed to this queue has completed on the GPU.
    pub fn wait_idle(&self) {
        objc2::rc::autoreleasepool(|_| {
            crate::gfx::async_encode::drain();
            crate::gfx::async_encode::sync_queue_fence_state(self);
            crate::gfx::flush_mtl4_open_batch_on_queue(self);
            if self.1.get()
                && self.fence_started()
                && let Some(qf) = self.7.borrow().clone()
            {
                if let Some(cb) = self.0.commandBuffer() {
                    let pending = self.pending_event_seq();
                    if pending > 0 && self.2.signaledValue() < pending {
                        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), pending);
                    }
                    if let Some(blit) = cb.blitCommandEncoder() {
                        blit.waitForFence(&qf);
                        blit.updateFence(&qf);
                        blit.endEncoding();
                    }
                    self.clear_last_enc_render();
                    cb.commit();
                    self.bump_m3_submit_epoch();
                    cb.waitUntilCompleted();
                }
                return;
            }
            let target = self.3.get();
            let mtl4_owns_tip = target > 0
                && self.5.borrow().as_ref().is_some_and(|m| {
                    m.last_order_seq() == target && m.last_m3_epoch() == self.m3_submit_epoch()
                });
            if self.1.get() || mtl4_owns_tip {
                if target == 0 || self.2.signaledValue() >= target {
                    return;
                }
                if mtl4_owns_tip && self.2.waitUntilSignaledValue_timeoutMS(target, 60_000) {
                    return;
                }
                if let Some(cb) = self.0.commandBuffer() {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), target);
                    cb.commit();
                    self.bump_m3_submit_epoch();
                    cb.waitUntilCompleted();
                }
            } else if let Some(cb) = self.0.commandBuffer() {
                if target > 0 && self.2.signaledValue() < target {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), target);
                }
                cb.commit();
                self.bump_m3_submit_epoch();
                cb.waitUntilCompleted();
            }
        });
    }
}

/// Outcome of [`Queue::signal_event_gpu`]: distinguishes an already-idle queue (no wait needed)
/// from a real command-buffer allocation failure (which callers must treat as fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalEventOutcome {
    /// A signal command buffer was committed for `(event, val)`; wait on `val`.
    Signaled,
    /// All prior work on the queue has already completed on the GPU; no wait needed.
    AlreadyIdle,
    /// Metal could not allocate a command buffer to signal the event; fail closed.
    Failed,
}

impl Queue {
    /// GPU-only ordering barrier (zero CPU stall): signal `(event, val)` after all work already
    /// committed to this queue completes on the GPU.
    pub fn signal_event_gpu(
        &self,
        event: &ProtocolObject<dyn MTLSharedEvent>,
        val: u64,
    ) -> SignalEventOutcome {
        if crate::mtl4::mtl4_enabled() && self.5.borrow().is_some() {
            if crate::gfx::async_encode::mtl4_async_enabled()
                && !self.fence_started()
                && let Some(outcome) =
                    crate::gfx::async_encode::try_enqueue_mtl4_signal_event(self, event, val)
            {
                return outcome;
            }
            if let Some(outcome) = objc2::rc::autoreleasepool(|_| {
                if crate::gfx::async_encode::enabled() {
                    crate::gfx::async_encode::drain();
                }
                crate::gfx::async_encode::sync_queue_fence_state(self);
                if self.fence_started() {
                    return None;
                }
                crate::gfx::flush_mtl4_open_batch_on_queue(self);
                if let Some(mtl4) = self.5.borrow().as_ref() {
                    let target = self.3.get();
                    let mtl4_owns_tip = target > 0
                        && target == mtl4.last_order_seq()
                        && mtl4.last_m3_epoch() == self.m3_submit_epoch();
                    if mtl4_owns_tip {
                        if self.2.signaledValue() >= target {
                            return Some(SignalEventOutcome::AlreadyIdle);
                        }
                        mtl4.signal_event(event, val);
                        return Some(SignalEventOutcome::Signaled);
                    }
                }
                None
            }) {
                return outcome;
            }
        }
        if let Some(outcome) = crate::gfx::async_encode::try_enqueue_signal_event(self, event, val) {
            return outcome;
        }
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
        objc2::rc::autoreleasepool(|_| {
            crate::gfx::async_encode::drain();
            crate::gfx::async_encode::sync_queue_fence_state(self);
            if self.1.get() {
                if self.fence_started()
                    && let Some(qf) = self.7.borrow().clone()
                {
                    let Some(cb) = self.0.commandBuffer() else {
                        return SignalEventOutcome::Failed;
                    };
                    let pending = self.pending_event_seq();
                    if pending > 0 && self.2.signaledValue() < pending {
                        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), pending);
                    }
                    if let Some(blit) = cb.blitCommandEncoder() {
                        blit.waitForFence(&qf);
                        blit.updateFence(&qf);
                        blit.endEncoding();
                    }
                    self.clear_last_enc_render();
                    cb.encodeSignalEvent_value(ev, val);
                    cb.commit();
                    self.bump_m3_submit_epoch();
                    return SignalEventOutcome::Signaled;
                }
                let target = self.3.get();
                if target == 0 || self.2.signaledValue() >= target {
                    return SignalEventOutcome::AlreadyIdle;
                }
                if let Some(cb) = self.0.commandBuffer() {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), target);
                    cb.encodeSignalEvent_value(ev, val);
                    cb.commit();
                    self.bump_m3_submit_epoch();
                    return SignalEventOutcome::Signaled;
                }
                SignalEventOutcome::Failed
            } else if let Some(cb) = self.0.commandBuffer() {
                let target = self.3.get();
                if target > 0 && self.2.signaledValue() < target {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.2), target);
                }
                cb.encodeSignalEvent_value(ev, val);
                cb.commit();
                self.bump_m3_submit_epoch();
                SignalEventOutcome::Signaled
            } else {
                SignalEventOutcome::Failed
            }
        })
    }
}
pub type Fence = std::sync::Arc<FenceEvents>;

pub struct FenceEvents(
    /// Initial shared event (kept for Epoch 0 and direct `Owed` test helpers).
    #[allow(dead_code)]
    pub(crate) Retained<ProtocolObject<dyn MTLSharedEvent>>,
    std::sync::Mutex<FenceState>,
    /// True while epoch 0 on `self.0` (`offset == 0`) is the only active epoch: lets
    /// `completed()` and satisfied `encode_wait()` read `self.0.signaledValue()` lock-free.
    AtomicBool,
);

struct FenceEpoch {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// `0` for CPU-initialised epochs (`raw == value`); `1` for GPU-rewound epochs (`raw == 0`
    /// until the command buffer signals `first_target + 1`).
    offset: u64,
    first_target: u64,
    last_target: u64,
    waiters: Vec<u64>,
}

impl FenceEpoch {
    fn landed_value(&self) -> Option<u64> {
        let raw = self.event.signaledValue();
        if raw < self.offset {
            return None;
        }
        if raw >= (1 << 62) {
            return Some(self.last_target);
        }
        Some(raw - self.offset)
    }
}

struct FenceState {
    epochs: std::collections::VecDeque<FenceEpoch>,
    /// `(event, raw, want)` from superseded epochs whose waiters still wait on `event`.
    carry_waiters: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64, u64)>,
}

impl FenceState {
    fn gc_and_completed(&mut self) -> u64 {
        let mut landed_idx = 0;
        let mut current = 0;
        for (i, ep) in self.epochs.iter().enumerate() {
            if let Some(v) = ep.landed_value() {
                landed_idx = i;
                current = v;
            }
        }
        if landed_idx > 0 {
            self.epochs.drain(..landed_idx);
        }
        self.carry_waiters
            .retain(|(ev, raw, _)| ev.signaledValue() < *raw);
        current
    }

    fn retire_active_waiters(&mut self) {
        if let Some(ep) = self.epochs.back_mut() {
            let offset = ep.offset;
            for want in ep.waiters.drain(..) {
                let raw = want.saturating_add(offset);
                if ep.event.signaledValue() < raw {
                    self.carry_waiters.push((ep.event.clone(), raw, want));
                }
            }
        }
    }
}

impl FenceEvents {
    pub(crate) fn new(
        event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        initial: u64,
    ) -> Self {
        event.setSignaledValue(initial);
        let mut epochs = std::collections::VecDeque::with_capacity(2);
        epochs.push_back(FenceEpoch {
            event: event.clone(),
            offset: 0,
            first_target: initial,
            last_target: initial,
            waiters: Vec::new(),
        });
        Self(
            event,
            std::sync::Mutex::new(FenceState {
                epochs,
                carry_waiters: Vec::new(),
            }),
            AtomicBool::new(true),
        )
    }

    /// Returns the `(MTLSharedEvent, raw)` pairs a GPU signal of D3D12 `value` must signal,
    /// starting a fresh `MTLSharedEvent` epoch whenever `value` rewinds or repeats.
    pub(crate) fn encode_signal(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
        value: u64,
    ) -> Result<Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>, &'static str> {
        let mut s = self.1.lock().unwrap_or_else(|e| e.into_inner());
        s.gc_and_completed();
        let needs_new_epoch = s
            .epochs
            .back()
            .is_none_or(|ep| value <= ep.last_target);
        let mut out = Vec::with_capacity(2);
        if needs_new_epoch {
            self.2.store(false, Ordering::Release);
            s.retire_active_waiters();
            let ev = crate::gfx::track_event(
                dev.newSharedEvent().ok_or("newSharedEvent failed")?,
            );
            let raw = value.saturating_add(1);
            out.push((ev.clone(), raw));
            s.epochs.push_back(FenceEpoch {
                event: ev,
                offset: 1,
                first_target: value,
                last_target: value,
                waiters: Vec::new(),
            });
        } else {
            let ep = s.epochs.back_mut().unwrap();
            ep.last_target = value;
            ep.waiters.retain(|&w| w > value);
            out.push((ep.event.clone(), value.saturating_add(ep.offset)));
        }
        s.carry_waiters.retain(|(ev, raw, want)| {
            if value >= *want {
                if ev.signaledValue() < *raw {
                    out.push((ev.clone(), *raw));
                }
                false
            } else {
                ev.signaledValue() < *raw
            }
        });
        Ok(out)
    }

    /// Returns the `(MTLSharedEvent, raw)` a GPU or CPU wait for `want` must wait on, or `None`
    /// when `want` is already satisfied with no pending rewind or repeat at or below `want`.
    pub(crate) fn encode_wait(
        &self,
        want: u64,
    ) -> Option<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> {
        if want == 0 {
            return None;
        }
        if self.2.load(Ordering::Acquire) {
            let raw = self.0.signaledValue();
            if raw < (1 << 62) && raw >= want {
                return None;
            }
        }
        let mut s = self.1.lock().unwrap_or_else(|e| e.into_inner());
        let current = s.gc_and_completed();
        if current >= want && s.epochs.iter().skip(1).all(|ep| ep.first_target > want) {
            return None;
        }
        let ep = s.epochs.back_mut()?;
        let raw = want.saturating_add(ep.offset);
        if ep.event.signaledValue() >= raw {
            return None;
        }
        if !ep.waiters.contains(&want) {
            ep.waiters.push(want);
        }
        Some((ep.event.clone(), raw))
    }
}
pub struct Pipeline(
    pub(crate) Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The shader's static samplers, which its argument buffer points at.
    pub(crate) Option<crate::gfx::StaticSamplers>,
    /// Whether the converter checks accesses against the buffer descriptor's length.
    pub(crate) bool,
    /// Hardware RayQuery path: encoder patches TLAS `gpuResourceID` + `useResource`.
    pub(crate) bool,
    /// Byte offset of `USER_HW_RT_TLAS` in the root argument block.
    pub(crate) Option<u32>,
);

/// A wrapped range of title memory.
pub struct Buffer {
    pub(crate) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) base: *const u8,
    pub(crate) len: usize,
    /// Long-lived title pools can join the queue residency set. Host tables
    /// stay encoder-named so each command buffer retains their allocation.
    pub(crate) pool: bool,
    _compute_pool_range: Option<crate::gfx::compute_dependencies::PoolRange>,
    /// `buf.gpuAddress()`, asked once (0: not yet): fixed for the buffer's life, and a message
    /// send per heap entry otherwise. Atomic so parallel encode workers can read it lock-free.
    pub(crate) gpu: AtomicU64,
    pub(crate) is_resident: AtomicBool,
    /// Liveness token for sticky descriptor-heap residency.
    pub(crate) alive: Alive,
    /// The residency set it is in (so that dropping it leaves the set).
    pub(crate) resident: std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLResidencySet>>>>,
    /// 2-generation texture-buffer view cache `(hot, cold)` keyed by `(start, width, pf, writable)`.
    /// Stores `(MTLTexture, cached gpuResourceID)` so repeated typed views skip ObjC calls.
    #[allow(clippy::type_complexity)]
    pub(crate) views: std::cell::RefCell<(
        baremetal_core::fast_hash::HashMap<(usize, usize, usize, bool), (Retained<ProtocolObject<dyn MTLTexture>>, u64)>,
        baremetal_core::fast_hash::HashMap<(usize, usize, usize, bool), (Retained<ProtocolObject<dyn MTLTexture>>, u64)>,
    )>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.alive.mark_dead();
        let views = self.views.get_mut();
        views.0.clear();
        views.1.clear();
        if let Some(set) = self.resident.get_mut().take() {
            let Some(_changes) = crate::gfx::RESIDENCY.changes() else { return };
            set.removeAllocation(ProtocolObject::from_ref(&*self.buf));
            residency_timed("pool_commit", Some(&set), || set.commit());
        }
    }
}

impl Pipeline {
    pub(crate) fn shallow_snapshot(&self) -> Self {
        Pipeline(self.0.clone(), self.1.clone(), self.2, self.3, self.4)
    }
}

impl Buffer {
    /// Lightweight unshared snapshot for off-lock async Metal encoding (no residency/drop side effects).
    pub(crate) fn shallow_snapshot(&self) -> Self {
        let gpu = self.gpu.load(std::sync::atomic::Ordering::Relaxed);
        let gpu = if gpu != 0 {
            gpu
        } else {
            let addr = self.buf.gpuAddress();
            self.gpu.store(addr, std::sync::atomic::Ordering::Relaxed);
            addr
        };
        Buffer {
            buf: self.buf.clone(),
            base: self.base,
            len: self.len,
            pool: self.pool,
            _compute_pool_range: None,
            gpu: AtomicU64::new(gpu),
            is_resident: AtomicBool::new(self.is_resident.load(std::sync::atomic::Ordering::Relaxed)),
            alive: Alive::inert(),
            resident: std::cell::RefCell::new(None),
            views: std::cell::RefCell::default(),
        }
    }

    /// Title-memory base this buffer wraps (for byte-offset from a resolved pointer).
    pub fn title_base(&self) -> *const u8 {
        self.base
    }

    /// Underlying Metal buffer for acceleration-structure geometry.
    pub fn metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buf
    }

    pub fn byte_len(&self) -> usize {
        self.buf.length()
    }

    #[inline]
    pub(crate) fn is_resident(&self) -> bool {
        self.is_resident.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn gpu_address_at(&self, title: *const u8) -> u64 {
        let mut gpu = self.gpu.load(Ordering::Relaxed);
        if gpu == 0 {
            gpu = self.buf.gpuAddress();
            self.gpu.store(gpu, Ordering::Relaxed);
        }
        gpu + (title as usize - self.base as usize) as u64
    }
}

/// `MTLResidencySet` exists (macOS 15 and later).
/// Whether the system GPU runs 64-bit image atomics (an `InterlockedMax` on an R32G32_UINT
/// view): Apple8 GPUs (M2) and later. Apple7 (M1) lacks them, and pipelines that use them fail
/// at creation (#117). shortcut: the family is the test, as Apple's feature tables give it; Metal
/// has no query for the atomics themselves.
pub fn image_atomics_64() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| MTLCreateSystemDefaultDevice().is_some_and(|d| d.supportsFamily(MTLGPUFamily::Apple8)))
}

/// Whether the default GPU has raster order groups: pixels that overlap at a rasterizer-ordered
/// view run one after another.
pub fn raster_order_groups() -> bool {
    MTLCreateSystemDefaultDevice().is_some_and(|d| d.areRasterOrderGroupsSupported())
}

fn sets_supported(dev: &Dev) -> bool {
    dev.respondsToSelector(objc2::sel!(newResidencySetWithDescriptor:error:))
}

/// The Mac's memory in bytes (`hw.memsize`), 0 if it cannot be read.
fn physical_memory() -> u64 {
    let (mut bytes, mut len) = (0u64, size_of::<u64>());
    // SAFETY: `hw.memsize` is a 64-bit value, written into `bytes`.
    let read = unsafe {
        libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut bytes).cast(), &mut len, std::ptr::null_mut(), 0)
    };
    if read == 0 { bytes } else { 0 }
}

/// `(the heaps' residency sets, the pool's set on the queues)` for `BAREMETAL_METAL_RESIDENCY_SETS`
/// (`asked`) on a Mac with `memory` bytes.
///
/// What a descriptor heap names is resident through the heap's own set, given to each command
/// buffer that uses the heap, so residency follows the frame. Naming it to every encoder with
/// `useResource` instead (`0`) cost the kernel about 155 ms per drawing render pass in the title's
/// world, whose heap names 37,000 allocations. The title's pool buffers stay named by the
/// encoders that use them on Macs with at most 16 GiB (#8), even when sets are forced.
/// Adding a pool set to each queue pins title memory alongside the descriptor heaps.
///
/// Guess: the heaps' sets are safe from 32 GiB. The world's heap set holds 17 to 18 GB, more
/// than a 16 or 18 GB Mac has, and none has run it: until one has, a smaller Mac keeps
/// `useResource` unless `heap` asks for the sets.
///
/// From 48 GiB the pool's queue set is the default too (#530): named per encoder, the pool's
/// no-copy buffers over title memory are wired again for each command buffer, and once the
/// system has trimmed part of them (memory asked for elsewhere around the world's first scene
/// change) a 70pct run never recovers: about 1 GB goes in and out of residency every second and
/// the frame goes from about 270 to 360-540 ms. In the queue set they stay resident, and the GPU
/// memory in use is the same 22 GB. Guess: 32 to 47 GiB Macs keep the encoders' naming until
/// one has run the world with the set.
fn residency_mode(asked: Option<&str>, supported: bool, memory: u64) -> (bool, bool) {
    match asked {
        Some("0") => (false, false),
        Some("heap") => (supported, false),
        Some(_) => (supported, supported && memory > 16 << 30),
        None => (supported && memory >= 24 << 30, supported && memory >= 48 << 30),
    }
}

impl Queue {
    /// Whether this queue uses host-ordered `MTLSharedEvent` command-buffer sequencing.
    #[inline]
    pub fn is_ordered(&self) -> bool {
        self.1.get()
    }

    /// The value the queue's order event has reached and the number of command buffers encoded
    /// with it: equal when every one of them has finished (when the host does not order, 0 and 0
    /// unless a submission held its signals, see `Queue`'s order event).
    pub fn order_state(&self) -> (u64, u64) {
        (self.2.signaledValue(), self.3.get())
    }
}

impl Metal {
    /// The system GPU and the installed converter (`BAREMETAL_MSC_DYLIB` overrides its path).
    /// Succeeds even if the converter is not installed so non-shader Metal operations still work;
    /// shader pipeline creation returns the load error instead of panicking.
    pub fn new() -> Result<Metal, String> {
        let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        if std::env::var("BAREMETAL_NO_APPNAP").as_deref() != Ok("0") {
            let opts = objc2_foundation::NSActivityOptions::UserInitiatedAllowingIdleSystemSleep
                | objc2_foundation::NSActivityOptions::LatencyCritical;
            let activity = objc2_foundation::NSProcessInfo::processInfo().beginActivityWithOptions_reason(
                opts,
                &objc2_foundation::NSString::from_str("BareMetal Metal GPU rendering"),
            );
            std::mem::forget(activity);
            tracing::info!("metal: suppressed App Nap (UserInitiatedAllowingIdleSystemSleep | LatencyCritical)");
        }
        let pass_timing = crate::pass_timing::PassTiming::new(&dev);
        let asked = baremetal_core::switches::METAL_RESIDENCY_SETS.var().ok();
        let memory = physical_memory();
        let (residency_sets, pool_sets) = residency_mode(asked.as_deref(), sets_supported(&dev), memory);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let mode = match (residency_sets, pool_sets) {
                (false, _) => "useResource per encoder",
                (true, false) => "a set per heap",
                (true, true) => "a set per heap and the pool's on the queues",
            };
            tracing::info!(
                mode,
                memory_gb = memory >> 30,
                switch = asked.as_deref().unwrap_or("unset"),
                request_residency = baremetal_core::env_on("BAREMETAL_METAL_REQUEST_RESIDENCY"),
                "metal: residency of what descriptor heaps name (BAREMETAL_METAL_RESIDENCY_SETS: 0, heap or 1)"
            );
        });
        // Pipelines put off past a frame's budget compile side by side (`within`); Metal's
        // default is two at a time. macOS 13.3.
        if dev.respondsToSelector(objc2::sel!(setShouldMaximizeConcurrentCompilation:)) {
            dev.setShouldMaximizeConcurrentCompilation(true);
        }
        let gate_stats = baremetal_core::env_on("BAREMETAL_TRACE_GATE")
            .then(|| dev.newBufferWithLength_options(4 * crate::gfx::GATE_STATS_WORDS, MTLResourceOptions::StorageModeShared))
            .flatten()
            .map(|b| {
                // SAFETY: a new shared buffer of that many bytes.
                unsafe { std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, 4 * crate::gfx::GATE_STATS_WORDS) };
                (b, std::cell::Cell::new(0.0))
            });
        let default_depth = crate::gfx::new_depth_state(&dev, &MTLDepthStencilDescriptor::new())
            .ok_or("Metal made no default depth-stencil state")?;
        let msc = Msc::try_open_default().map(std::sync::Arc::new);
        let texbuf_window = texbuf_window_on(
            baremetal_core::switches::TEXBUF_WINDOW.on(),
            msc.as_ref().is_ok_and(|m| m.converts_unaligned_typed()),
        );
        let trace_fails = {
            since_start();
            std::env::var_os("BAREMETAL_TRACE_GPU_FAILS")
                .is_some_and(|v| !v.is_empty() && v != "0")
        };
        let (pre_gate, pre_gates) = crate::gfx::precompile_gate(&dev);
        let gate = std::cell::OnceCell::new();
        let _ = gate.set(pre_gate);
        let gates = std::cell::OnceCell::new();
        let _ = gates.set(pre_gates);
        let ambient = crate::gfx::ambient::Ambient::precompile(&dev);
        crate::detile::precompile(&dev);
        let hazard_untracked = {
            let on = baremetal_core::switches::HAZARD_UNTRACKED.on();
            if on {
                tracing::info!(
                    "metal: buffers/textures Untracked; barrier-only fence waves (BAREMETAL_HAZARD_UNTRACKED)"
                );
            }
            on
        };
        let gate_ring_opts = {
            let storage = if trace_fails {
                MTLResourceOptions::StorageModeShared
            } else {
                MTLResourceOptions::StorageModePrivate
            };
            if hazard_untracked {
                storage | MTLResourceOptions::HazardTrackingModeUntracked
            } else {
                storage
            }
        };
        Ok(Metal {
            dev,
            msc,
            residency_sets,
            pool_sets,
            pool_set: Default::default(),
            pool_set_ids: Default::default(),
            counts: Default::default(),
            archive: Default::default(),
            compiling: Default::default(),
            compiling_render: Default::default(),
            trace_fails,
            encoder_status: std::env::var("BAREMETAL_TRACE_GPU_FAILS").map_or(true, |v| v.trim() != "names"),
            passes_per_buffer: baremetal_core::switches::PASSES_PER_BUFFER
                .var()
                .ok()
                .map(|v| v.parse().unwrap_or(0)),
            hazard_untracked,
            inline_compute_fills: {
                let on = baremetal_core::env_on("BAREMETAL_INLINE_COMPUTE_FILLS");
                if on {
                    tracing::info!(
                        "metal: tiny fill-only blits between compute stay in the compute encoder (BAREMETAL_INLINE_COMPUTE_FILLS)"
                    );
                }
                on
            },
            inline_fill_pso: Default::default(),
            #[cfg(test)]
            test_encode_counts: Default::default(),
            frame_overlap: baremetal_core::switches::FRAME_OVERLAP.on(),
            request_residency: baremetal_core::env_on("BAREMETAL_METAL_REQUEST_RESIDENCY"),
            residency_detach: baremetal_core::env_on("BAREMETAL_METAL_RESIDENCY_DETACH"),
            committed: Default::default(),
            ambient: std::cell::RefCell::new(ambient),
            metalfx: Default::default(),
            metalfx_upscale: Default::default(),
            interp_capture: std::cell::Cell::new(crate::present_interp::switch_enabled()),
            interp_inputs: Default::default(),
            bvh_metal: Default::default(),
            pipe_names: Default::default(),
            pass_timing,
            samples: Default::default(),
            trace_enc: Default::default(),
            trace_args: Default::default(),
            gate,
            gates,
            guest: Default::default(),
            gate_dispatches: Default::default(),
            gate_stats,
            cb_pipes: Default::default(),
            fill_notes: Default::default(),
            cb_fills: Default::default(),
            kept_until_done: Default::default(),
            compute_pool_ranges: Default::default(),
            samplers: Default::default(),
            default_depth,
            texbuf_window,
            texbuf_alignments: Box::new([const { std::cell::Cell::new(0) }; 256]),
            mtl4: Default::default(),
            gate_table_scratch: Default::default(),
            gate_used_scratch: Default::default(),
            gate_ring: std::cell::RefCell::new(crate::gfx::BufferRing::new(gate_ring_opts, 256 * 1024)),
            gate_table_ring: std::cell::RefCell::new(crate::gfx::BufferRing::new(
                if hazard_untracked {
                    MTLResourceOptions::StorageModeShared
                        | MTLResourceOptions::HazardTrackingModeUntracked
                } else {
                    MTLResourceOptions::StorageModeShared
                },
                256 * 1024,
            )),
            clear_rect_scratch: Default::default(),
            encode_workers: std::cell::RefCell::new(crate::encode_parallel::EncodeWorkerPool::new(
                gate_ring_opts,
            )),
            hazard_scratch: Default::default(),
            side_programs: side_programs(),
            side_min_dispatches: side_min_dispatches(),
            sides: Default::default(),
            side_moves: Default::default(),
            side_async_moves: std::sync::Arc::new(AtomicU64::new(0)),
            queue_fence_order: std::env::var("BAREMETAL_QUEUE_FENCE_ORDER").as_deref() == Ok("1"),
            has_buffer_backed_2d_textures: AtomicBool::new(false),
        })
    }

    #[inline]
    pub(crate) fn texbuf_alignment(&self, pf: MTLPixelFormat, elem_bytes: usize) -> usize {
        let idx = pf.0;
        if idx < self.texbuf_alignments.len() {
            let cached = self.texbuf_alignments[idx].get();
            if cached != 0 {
                return (cached as usize).max(elem_bytes);
            }
            let align = self.dev.minimumTextureBufferAlignmentForPixelFormat(pf);
            if let Ok(short) = u16::try_from(align.max(1)) {
                self.texbuf_alignments[idx].set(short);
            }
            align.max(elem_bytes)
        } else {
            self.dev.minimumTextureBufferAlignmentForPixelFormat(pf).max(elem_bytes)
        }
    }

    /// A test backend with both a Metal device and a working shader converter.
    pub fn for_shader_test() -> Option<Self> {
        let metal = crate::msc::test_resource(Self::new())?;
        crate::msc::test_resource(metal.msc())?;
        Some(metal)
    }

    pub(crate) fn msc(&self) -> Result<&Msc, String> {
        self.msc.as_deref().map_err(Clone::clone)
    }

    /// What makes compute pipeline states: all of it may go to another thread.
    pub(crate) fn compiler(&self) -> Result<Compiler, String> {
        Ok(Compiler { dev: self.dev.clone(), msc: self.msc.clone()?, archive: self.archive().cloned() })
    }

    /// The pipeline archive, if the cache is on.
    pub(crate) fn archive(&self) -> Option<&std::sync::Arc<crate::archive::Archive>> {
        self.archive.get_or_init(|| crate::archive::Archive::open(&self.dev)).as_ref()
    }

    /// Pass timing on, whatever `BAREMETAL_PASS_TIMING` says (`pass_timing.rs`); off if the GPU
    /// cannot sample timestamps at stage boundaries.
    #[cfg(test)]
    pub(crate) fn with_pass_timing(mut self) -> Metal {
        self.pass_timing = crate::pass_timing::PassTiming::on(&self.dev);
        self
    }

    /// Pass timing with `BAREMETAL_PASS_TIMING_SPLIT_COMPUTE=1` for tests.
    #[cfg(test)]
    pub(crate) fn with_pass_timing_split_compute(mut self) -> Metal {
        self.pass_timing = crate::pass_timing::PassTiming::on_with_split(&self.dev, true);
        self
    }

    /// Compute passes of the programs whose names contain one of `hashes` run on a second queue
    /// (`BAREMETAL_SIDE_QUEUE`), whatever the switch says.
    pub fn with_side_queue(mut self, hashes: &[&str]) -> Metal {
        self.side_programs = hashes.iter().map(|h| h.to_ascii_lowercase()).collect();
        self
    }

    /// Async-encode compute passes with at least `min` active dispatches may run on a second queue
    /// (`BAREMETAL_SIDE_QUEUE_MIN`), whatever the switch says. `0` turns the threshold path off.
    pub fn with_side_min_dispatches(mut self, min: usize) -> Metal {
        self.side_min_dispatches = min;
        self
    }

    /// Compute passes moved to a second queue so far (`BAREMETAL_SIDE_QUEUE` / `_MIN`).
    pub fn side_passes(&self) -> u64 {
        self.side_moves.get() + self.side_async_moves.load(Ordering::Relaxed)
    }

    /// Send-safe second Metal queue + go/done events (async encode worker opens these per queue_id).
    #[allow(dead_code)]
    pub(crate) fn new_side_queue_bundle(&self) -> Option<SideQueueBundle> {
        Some(SideQueueBundle {
            queue: crate::encode_parallel::SendObj(self.dev.newCommandQueue()?),
            go: crate::encode_parallel::SendObj(crate::gfx::track_event(self.dev.newSharedEvent()?)),
            done: crate::encode_parallel::SendObj(crate::gfx::track_event(self.dev.newSharedEvent()?)),
        })
    }

    /// At most `n` passes of a submission in one command buffer (0: no limit).
    pub fn with_passes_per_buffer(mut self, n: usize) -> Metal {
        self.passes_per_buffer = Some(n);
        self
    }

    /// Untracked buffers/textures and barrier-only fence waves (`BAREMETAL_HAZARD_UNTRACKED`).
    pub fn with_hazard_untracked(mut self, on: bool) -> Metal {
        self.hazard_untracked = on;
        self
    }

    /// Resource options for a new buffer: storage bits, plus Untracked when the switch is on.
    pub(crate) fn buffer_options(&self, storage: MTLResourceOptions) -> MTLResourceOptions {
        if self.hazard_untracked {
            storage | MTLResourceOptions::HazardTrackingModeUntracked
        } else {
            storage
        }
    }

    /// Hazard mode on a texture descriptor when the switch is on (device default is Tracked).
    pub(crate) fn apply_texture_hazard(&self, td: &MTLTextureDescriptor) {
        if self.hazard_untracked {
            td.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        }
    }

    pub(crate) fn passes_per_buffer(&self, passes: usize) -> usize {
        let overlap = self.frame_overlap
            && self.pass_timing.is_none()
            && crate::gfx::current_in_flight() < crate::gfx::PARALLEL_SPLIT_MAX_FLIGHTS;
        pass_limit(self.passes_per_buffer, overlap, passes)
    }

    /// Command buffers committed for submissions so far.
    pub fn command_buffers(&self) -> u64 {
        self.committed.get()
    }

    /// All residency through `MTLResidencySet` (`true`: the heaps' sets and the pool's on the
    /// queues, where the system has sets) or `useResource` in every encoder (`false`).
    pub fn with_residency_sets(mut self, on: bool) -> Metal {
        self.residency_sets = on && sets_supported(&self.dev);
        self.pool_sets = self.residency_sets;
        self
    }

    /// Heaps' sets ask to stay resident (`BAREMETAL_METAL_REQUEST_RESIDENCY`).
    pub fn with_requested_residency(mut self, on: bool) -> Metal {
        self.request_residency = on;
        self
    }

    /// Pool set stays off the queue; residency is requested after each of its commits
    /// (`BAREMETAL_METAL_RESIDENCY_DETACH`).
    pub fn with_residency_detach(mut self, on: bool) -> Metal {
        self.residency_detach = on;
        self
    }

    /// Whether the pool set is kept off the command queue (`BAREMETAL_METAL_RESIDENCY_DETACH`).
    #[inline]
    pub fn residency_detach(&self) -> bool {
        self.residency_detach
    }

    /// The heaps' sets alone, whatever the Mac's memory: what [`Metal::new`] chooses on a large one.
    pub fn with_heap_sets(mut self) -> Metal {
        self.residency_sets = sets_supported(&self.dev);
        self.pool_sets = false;
        self
    }

    /// Order consecutive command buffers with a persistent `MTLFence` (`BAREMETAL_QUEUE_FENCE_ORDER`).
    pub fn with_queue_fence_order(mut self, on: bool) -> Metal {
        self.queue_fence_order = on;
        self
    }

    /// Metal's own estimate of how much GPU memory this device can keep
    /// resident at once, in bytes (`recommendedMaxWorkingSetSize`).
    pub fn recommended_working_set(&self) -> u64 {
        self.dev.recommendedMaxWorkingSetSize()
    }
}

/// A metallib image to a library, loaded from memory (`newLibraryWithData`): no file is written,
/// opened or deleted per library (#49). The bytes are copied into the dispatch data, so Metal may
/// keep it after `lib` is gone.
pub(crate) fn load_library(dev: &Dev, lib: &[u8]) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    let data = dispatch2::DispatchData::from_bytes(lib);
    let library = dev.newLibraryWithData_error(&data).map_err(|e| e.localizedDescription().to_string())?;
    crate::memory_trace::record(crate::memory_trace::Activity::Library);
    Ok(library)
}

type Job = Box<dyn FnOnce() + Send>;

/// Pipelines waiting for a `pipeline-compile` thread. The one asked for last goes first: it is
/// the one a frame may be waiting for, behind those earlier frames put off.
static JOBS: (std::sync::Mutex<Vec<Job>>, std::sync::Condvar) = (std::sync::Mutex::new(Vec::new()), std::sync::Condvar::new());

/// Runs `job` on one of the `pipeline-compile` threads, started at the first: the performance
/// cores but two, at the lowest priority of the default QoS class, like the shader prewarm pool.
/// Metal's compiler service runs a request at the QoS of the thread that sends it, so one thread
/// per core at the default priority took every core from the title's threads while a cold world
/// came into view, and the frame stopped until the backlog was gone (#605).
fn compile_later(job: Job) {
    static THREADS: std::sync::Once = std::sync::Once::new();
    THREADS.call_once(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        for _ in 0..baremetal_platform::thread::pool_size(cores) {
            let _ = std::thread::Builder::new().name("pipeline-compile".into()).spawn(|| {
                baremetal_platform::thread::lower_priority();
                loop {
                    let mut jobs = JOBS.0.lock().unwrap_or_else(|e| e.into_inner());
                    let job = loop {
                        match jobs.pop() {
                            Some(job) => break job,
                            None => jobs = JOBS.1.wait(jobs).unwrap_or_else(|e| e.into_inner()),
                        }
                    };
                    drop(jobs);
                    objc2::rc::autoreleasepool(|_| job());
                }
            });
        }
    });
    JOBS.0.lock().unwrap_or_else(|e| e.into_inner()).push(job);
    JOBS.1.notify_one();
}

/// Set when a compile job ends, however it ends. Any number of lookups of the same pipeline can
/// wait on it, which a receiver (taken by one lookup) cannot do.
#[derive(Default)]
pub(crate) struct CompileDone {
    done: std::sync::Mutex<bool>,
    ready: std::sync::Condvar,
}

impl CompileDone {
    fn is_done(&self) -> bool {
        *self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.ready.notify_all();
    }
}

/// Marks its compile done when the job drops it, by panic too.
struct Finish(std::sync::Arc<CompileDone>);

impl Drop for Finish {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// Completion notification for a new render compile. Its result stays in the Metal cache.
pub struct RenderCompileWait {
    done: std::sync::Arc<CompileDone>,
    started: std::time::Instant,
    budget: std::time::Duration,
}

impl RenderCompileWait {
    pub fn wait(self) {
        let left = self.budget.saturating_sub(self.started.elapsed());
        let done = self.done.done.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.done.ready.wait_timeout_while(done, left, |done| !*done);
    }
}

enum RenderWaitScope {
    Inline,
    Capture,
    Waiting(RenderCompileWait),
}

thread_local! {
    static RENDER_WAIT: std::cell::RefCell<RenderWaitScope> = const { std::cell::RefCell::new(RenderWaitScope::Inline) };
}

/// Captures the wait for a new mesh pipeline instead of waiting during pipeline lookup.
pub fn defer_render_compile<R>(lookup: impl FnOnce() -> R) -> (R, Option<RenderCompileWait>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RENDER_WAIT.replace(RenderWaitScope::Inline);
        }
    }
    assert!(RENDER_WAIT.with_borrow(|state| matches!(state, RenderWaitScope::Inline)));
    RENDER_WAIT.replace(RenderWaitScope::Capture);
    let _reset = Reset;
    let result = lookup();
    let wait = match RENDER_WAIT.replace(RenderWaitScope::Inline) {
        RenderWaitScope::Waiting(wait) => Some(wait),
        _ => None,
    };
    (result, wait)
}

/// `BAREMETAL_RENDER_COMPILE_OFFLOCK` (on unless `0`): new vertex/pixel render pipelines, like mesh
/// ones, hand their compile wait to the recording caller when it asks to capture it.
pub fn render_offlock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_RENDER_COMPILE_OFFLOCK").as_deref() != Ok("0"))
}

/// `BAREMETAL_COMPUTE_COMPILE_OFFLOCK=1`: a new compute pipeline hands its compile wait to the
/// recording caller when it asks to capture it ([`defer_render_compile`]), as render ones do.
pub fn compute_offlock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::COMPUTE_COMPILE_OFFLOCK.on())
}

/// A transient lookup result whose compile wait will be collected by the recording caller.
pub fn render_compile_wait_pending() -> bool {
    RENDER_WAIT.with_borrow(|state| matches!(state, RenderWaitScope::Waiting(_)))
}

/// Hands the recording caller a wait for `done`, if it asked to capture one.
fn capture_render_wait(budget: std::time::Duration, done: &std::sync::Arc<CompileDone>) -> bool {
    if budget.is_zero() {
        return false;
    }
    RENDER_WAIT.with_borrow_mut(|state| {
        if !matches!(state, RenderWaitScope::Capture) {
            return false;
        }
        *state = RenderWaitScope::Waiting(RenderCompileWait { done: done.clone(), started: std::time::Instant::now(), budget });
        true
    })
}

/// What the job `start` gives makes, on a `pipeline-compile` thread, if it comes within `wait`.
/// `None` while it is still being made: the same `key` later picks it up, without waiting again
/// (its draws come many times a frame, and frames after the first would stall on it in turn).
pub(crate) fn within<T: 'static, J: FnOnce() -> T + Send + 'static>(
    compiling: &Compiling<T>,
    key: [u8; 32],
    wait: std::time::Duration,
    _mesh: bool,
    start: impl FnOnce() -> Result<J, String>,
) -> Result<Option<T>, String> {
    use std::sync::mpsc::RecvTimeoutError;
    let started = compiling.borrow_mut().remove(&key);
    let (rx, done, wait) = match started {
        Some((rx, done)) => {
            // Another lookup's compile is still running: a caller that records again defers on
            // it too, so its draw is not put off for want of a wait.
            if !done.is_done() && capture_render_wait(wait, &done) {
                compiling.borrow_mut().insert(key, (rx, done));
                return Ok(None);
            }
            (rx, done, std::time::Duration::ZERO)
        }
        None => {
            let job = start()?;
            let (tx, rx) = std::sync::mpsc::channel();
            let done = std::sync::Arc::new(CompileDone::default());
            let finish = Finish(done.clone());
            compile_later(Box::new(move || {
                let _finish = finish;
                let _ = tx.send(crate::archive::Sendable(job()));
            }));
            if capture_render_wait(wait, &done) {
                compiling.borrow_mut().insert(key, (rx, done));
                return Ok(None);
            }
            (rx, done, wait)
        }
    };
    match rx.recv_timeout(wait) {
        Ok(made) => Ok(Some(made.0)),
        Err(RecvTimeoutError::Timeout) => {
            compiling.borrow_mut().insert(key, (rx, done));
            Ok(None)
        }
        Err(RecvTimeoutError::Disconnected) => Err("the pipeline's compile thread ended without a result".into()),
    }
}

#[test]
fn a_new_mesh_compile_can_be_waited_on_outside_the_lookup() {
    use std::sync::mpsc;
    use std::time::Duration;

    let compiling = Compiling::<u8>::default();
    let key = [1; 32];
    let budget = Duration::from_secs(3);
    let (release_worker, worker) = mpsc::channel();
    let (first, wait) = defer_render_compile(|| {
        within(&compiling, key, budget, true, || Ok(move || {
            worker.recv_timeout(budget).expect("lookup should return before the worker finishes");
            7
        }))
    });
    assert_eq!(first.unwrap(), None);
    assert!(!render_compile_wait_pending(), "capture is scoped to lookup");
    let wait = wait.expect("the new compile exposes a wait");

    let never_start = || -> Result<fn() -> u8, String> { panic!("already queued") };
    let (running, another_wait) = defer_render_compile(|| {
        within(&compiling, key, budget, true, never_start)
    });
    assert_eq!(running.unwrap(), None);
    let another_wait = another_wait.expect("a second lookup of a running compile defers on it too");

    release_worker.send(()).unwrap();
    wait.wait();
    another_wait.wait();
    assert_eq!(within(&compiling, key, Duration::ZERO, true, never_start).unwrap(), Some(7));

    // Verify non-mesh (compute / vertex) compiles also defer cleanly under `defer_render_compile`.
    let key2 = [2; 32];
    let (tx2, rx2) = mpsc::channel();
    let (first2, wait2) = defer_render_compile(|| {
        within(&compiling, key2, budget, false, || Ok(move || {
            rx2.recv_timeout(budget).expect("non-mesh lookup should defer too");
            9
        }))
    });
    assert_eq!(first2.unwrap(), None);
    let wait2 = wait2.expect("non-mesh compile exposes a wait under defer_render_compile");
    tx2.send(()).unwrap();
    wait2.wait();
    assert_eq!(within(&compiling, key2, Duration::ZERO, false, never_start).unwrap(), Some(9));
}

fn compile_key(dxil: &[u8], layout: Option<&RootLayout>) -> [u8; 32] {
    *blake3::Hasher::new().update(dxil).update(format!("{layout:?}").as_bytes()).finalize().as_bytes()
}

pub(crate) struct Compiler {
    pub(crate) dev: Dev,
    pub(crate) msc: std::sync::Arc<Msc>,
    pub(crate) archive: Option<std::sync::Arc<crate::archive::Archive>>,
}

// SAFETY: Metal's devices may be used from any thread; the converter and the archive are `Sync`.
unsafe impl Send for Compiler {}

/// The compiler-crash memo's key of a compute pipeline: its DXIL, and the converter target its
/// library was made for when there is one (`BAREMETAL_MSC_TARGET=1`, #745), so a crash with one
/// library does not refuse the other. Without a target the key is the DXIL's alone, as before.
fn crash_key(dxil: &[u8], target: Option<&str>) -> String {
    match target {
        Some(t) => crate::disk::key(&[dxil, t.as_bytes()]),
        None => crate::disk::key(&[dxil]),
    }
}

impl Compiler {
    /// DXIL to a compute pipeline state: converted, loaded, then from the archive or compiled.
    fn compute(&self, dxil: &[u8], layout: Option<&RootLayout>) -> Result<ComputeState, String> {
        // A pipeline that crashed Metal's compiler on an earlier run would only crash it again.
        let crash_key = crash_key(dxil, self.msc.target_key());
        if crate::disk::crashed(crash_key.as_bytes()) {
            return Err("Metal's compiler crashed on it on an earlier run".into());
        }
        let (_, lib) = self.msc.convert_with(dxil, None, layout, false).map_err(|e| e.to_string())?;
        let l = load_library(&self.dev, &lib)?;
        let name = l
            .functionNames()
            .iter()
            .next()
            .ok_or("converted library is empty")?;
        let f = l.newFunctionWithName(&name).ok_or("no function")?;
        let d = MTLComputePipelineDescriptor::new();
        d.setComputeFunction(Some(&f));
        let pso = match &self.archive {
            Some(a) => a.compute(&self.dev, &d, &crash_key),
            None => crate::archive::compile_compute(&self.dev, &d, &crash_key, None),
        }?;
        crate::memory_trace::record(crate::memory_trace::Activity::Compute);
        Ok(pso)
    }
}

/// The Metal device and creation settings shared with the title's handle registry.
pub struct SyncDevice<D = Dev> {
    dev: D,
    ordered: bool,
}

impl Metal {
    fn sync_device(&self) -> SyncDevice<&Dev> {
        SyncDevice { dev: &self.dev, ordered: self.residency_sets && !self.pool_sets }
    }

    pub fn shared_sync_device(&self) -> SyncDevice {
        let sync = self.sync_device();
        SyncDevice { dev: sync.dev.clone(), ordered: sync.ordered }
    }
}

impl<D: std::borrow::Borrow<Dev>> SyncDevice<D> {
    pub fn create_queue(&self) -> Result<Queue, String> {
        self.create_queue_with_extra(None)
    }

    pub(crate) fn create_queue_with_extra(
        &self,
        shared_extra: Option<std::sync::Arc<std::sync::Mutex<crate::mtl4::Mtl4ExtraResidency>>>,
    ) -> Result<Queue, String> {
        // Default MTLCommandQueue allows 64 uncompleted command buffers; a single world frame
        // submits ~70-90 CBs, so give each queue 256 slots to avoid driver-side ring stalls.
        const QUEUE_MAX_COMMAND_BUFFERS: usize = 256;
        let q = self
            .dev.borrow()
            .newCommandQueueWithMaxCommandBufferCount(QUEUE_MAX_COMMAND_BUFFERS)
            .or_else(|| self.dev.borrow().newCommandQueue())
            .ok_or("newCommandQueue failed")?;
        queue_made();
        let order = crate::gfx::track_event(self.dev.borrow().newSharedEvent().ok_or("newSharedEvent failed")?);
        // With the heaps' sets alone the host orders the queue's work from the start; with the
        // pool's set too, from when that set joins the queue (`make_resident`).
        let ordered = self.ordered;
        let queue = Queue(
            q,
            std::cell::Cell::new(ordered),
            order,
            std::cell::Cell::new(0),
            Default::default(),
            Default::default(),
            std::cell::Cell::new(false),
            Default::default(),
            std::cell::Cell::new(false),
            std::cell::Cell::new(0),
            std::cell::Cell::new(0),
            std::cell::Cell::new(0),
        );
        if crate::mtl4::mtl4_enabled() {
            // Eager create so residency mirroring and first submit share one fail-closed path.
            let mtl4 = match shared_extra {
                Some(extra) => crate::mtl4::Mtl4Queue::try_create_shared(self.dev.borrow(), extra),
                None => crate::mtl4::Mtl4Queue::try_create(self.dev.borrow()),
            };
            if let Some(mtl4) = mtl4 {
                *queue.5.borrow_mut() = Some(mtl4);
            }
        }
        Ok(queue)
    }

    pub fn create_fence(&self, initial: u64) -> Result<Fence, String> {
        let e = crate::gfx::track_event(self.dev.borrow().newSharedEvent().ok_or("newSharedEvent failed")?);
        Ok(std::sync::Arc::new(FenceEvents::new(e, initial)))
    }
}

impl ComputeBackend for Metal {
    type Queue = Queue;
    type Fence = Fence;
    type Buffer = Buffer;
    type Pipeline = Pipeline;
    type Heap = crate::gfx::Heap;

    fn create_queue(&self) -> Result<Queue, String> {
        let extra = (crate::mtl4::mtl4_enabled() && !self.mtl4.dead.get())
            .then(|| self.mtl4.shared_extra(&self.dev))
            .flatten();
        self.sync_device().create_queue_with_extra(extra)
    }

    fn create_fence(&self, initial: u64) -> Result<Fence, String> {
        self.sync_device().create_fence(initial)
    }

    fn allocated_bytes(&self) -> u64 {
        self.dev.currentAllocatedSize() as u64
    }

    fn work_mark(&self) -> Option<u64> {
        Some(crate::gfx::work_mark())
    }

    fn work_done(&self, mark: u64) -> bool {
        crate::gfx::work_done(mark)
    }

    fn queue_in_flight(&self, queue: &Self::Queue) -> u64 {
        queue.in_flight_cbs()
    }

    fn queue_commit_progress(&self, queue: &Self::Queue) -> Option<(u64, u64)> {
        if queue.fence_started() {
            if !queue.1.get() {
                return None;
            }
            let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
            let committed = queue.submitted_count();
            let in_flight = crate::gfx::queue_flights_in_flight(queue_id)
                .saturating_add(crate::gfx::async_encode::queued_for_queue(queue_id));
            return Some((committed, committed.saturating_sub(in_flight)));
        }
        if queue.1.get()
            || (crate::mtl4::mtl4_enabled()
                && queue.5.borrow().is_some()
                && queue.3.get() > 0)
        {
            Some((queue.3.get(), queue.2.signaledValue()))
        } else {
            None
        }
    }

    fn global_in_flight(&self) -> u64 {
        crate::gfx::global_flights_in_flight()
    }

    fn supports_error_safe_event_wait(&self) -> bool {
        true
    }

    fn reclaim_completed(&self) {
        self.let_go_of_done();
    }

    fn traces_fills(&self) -> bool {
        self.gate_stats.is_some()
    }

    fn note_fill(&self, at: *const u8, what: String) {
        let mut notes = self.fill_notes.borrow_mut();
        // Notes of fills never encoded (a dropped pass) must not pile up.
        if notes.len() >= 4096 {
            notes.clear();
        }
        notes.insert(at as usize, what);
    }

    fn wrap_title_memory(&self, ptr: *mut u8, len: usize) -> Result<Buffer, String> {
        let p = NonNull::new(ptr.cast()).ok_or("null title memory")?;
        // SAFETY: the caller keeps `ptr..ptr+len` mapped while the buffer and its work live.
        let buf = unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    p,
                    len,
                    self.buffer_options(MTLResourceOptions::StorageModeShared),
                    None,
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the range (alignment or size)")?;
        let compute_pool_range = self.compute_pool_ranges.track(&buf, ptr, len);
        Ok(Buffer {
            buf,
            base: ptr,
            len,
            pool: true,
            _compute_pool_range: compute_pool_range,
            gpu: Default::default(),
            is_resident: Default::default(),
            alive: Alive::new(),
            resident: Default::default(),
            views: Default::default(),
        })
    }

    fn wrap_title_memory_tracked(
        &self,
        ptr: *mut u8,
        len: usize,
        released: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Buffer, String> {
        let p = NonNull::new(ptr.cast()).ok_or("null title memory")?;
        let done = released.clone();
        // Wait-free signal only: the deallocator can run on a Metal GCD thread, so it must never
        // take host locks or invoke title allocators.
        let dealloc = block2::RcBlock::new(move |_: NonNull<std::ffi::c_void>, _: usize| {
            done.store(true, Ordering::Release);
        });
        // SAFETY: the caller keeps `ptr..ptr+len` mapped until `released` becomes true.
        let buf = unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    p,
                    len,
                    self.buffer_options(MTLResourceOptions::StorageModeShared),
                    Some(&dealloc),
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the range (alignment or size)")?;
        let compute_pool_range = self.compute_pool_ranges.track(&buf, ptr, len);
        Ok(Buffer {
            buf,
            base: ptr,
            len,
            // Short-lived host buffers stay encoder-named instead of joining the queue pool set,
            // so each command buffer retains the allocation directly and `Buffer::drop` never
            // mutates `pool_set` while prior work is still in flight.
            pool: false,
            _compute_pool_range: compute_pool_range,
            gpu: Default::default(),
            is_resident: Default::default(),
            alive: Alive::new(),
            resident: Default::default(),
            views: Default::default(),
        })
    }

    fn wrap_title_span(&self, len: usize, pieces: &[(usize, *mut u8, usize)]) -> Result<(Buffer, *mut u8), String> {
        let (ptr, len) = crate::mem::Stitch::new(len, pieces)?.into_raw();
        let p = NonNull::new(ptr.cast()).ok_or("null stitched memory")?;
        // The range is unmapped when Metal lets go of the buffer (work in flight keeps it).
        let range = (ptr as usize, len);
        let free = block2::RcBlock::new(move |_: NonNull<std::ffi::c_void>, _: usize| {
            // SAFETY: the stitch made above, which only this buffer used.
            unsafe { crate::mem::Stitch::free(range.0 as *mut u8, range.1) };
        });
        // SAFETY: `ptr..ptr+len` is mapped until the deallocator runs.
        let buf = unsafe {
            self.dev.newBufferWithBytesNoCopy_length_options_deallocator(
                p,
                len,
                self.buffer_options(MTLResourceOptions::StorageModeShared),
                Some(&free),
            )
        };
        let Some(buf) = buf else {
            // SAFETY: no buffer was made over the range.
            unsafe { crate::mem::Stitch::free(ptr, len) };
            return Err("newBufferWithBytesNoCopy refused a stitched range".into());
        };
        Ok((
            Buffer {
                buf,
                base: ptr,
                len,
                // Transient stitched spans stay encoder-named instead of joining `pool_set`, so
                // each command buffer retains the buffer directly until Metal's Stitch deallocator runs.
                pool: false,
                _compute_pool_range: None,
                gpu: Default::default(),
                is_resident: Default::default(),
                alive: Alive::new(),
                resident: Default::default(),
                views: Default::default(),
            },
            ptr,
        ))
    }

    fn wrap_title_alias(&self, ptr: *mut u8, len: usize) -> Result<Buffer, String> {
        let p = NonNull::new(ptr.cast()).ok_or("null title alias")?;
        // SAFETY: the caller keeps `ptr..ptr+len` mapped while the buffer and its work live.
        let buf = unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    p,
                    len,
                    self.buffer_options(MTLResourceOptions::StorageModeShared),
                    None,
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the alias range (alignment or size)")?;
        Ok(Buffer {
            buf,
            base: ptr,
            len,
            // Transient virtual-address aliases stay encoder-named instead of joining `pool_set`
            // so `prune_aliases` / `forget_released` never mutate `pool_set` behind in-flight work.
            pool: false,
            _compute_pool_range: None,
            gpu: Default::default(),
            is_resident: Default::default(),
            alive: Alive::new(),
            resident: Default::default(),
            views: Default::default(),
        })
    }

    fn host_buffer(&self, len: usize) -> Result<(Buffer, *mut u8), String> {
        let buf = self
            .dev
            .newBufferWithLength_options(len, self.buffer_options(MTLResourceOptions::StorageModeShared))
            .ok_or("no host buffer")?;
        let base = buf.contents().as_ptr().cast::<u8>();
        let compute_pool_range = self.compute_pool_ranges.track(&buf, base, len);
        let buffer = Buffer {
            buf,
            base,
            len,
            pool: false,
            _compute_pool_range: compute_pool_range,
            gpu: Default::default(),
            is_resident: Default::default(),
            alive: Alive::new(),
            resident: Default::default(),
            views: Default::default(),
        };
        Ok((buffer, base))
    }

    fn make_resident(&self, queue: &Queue, buffers: &[&Buffer]) -> Result<(), String> {
        if !self.pool_sets {
            return Ok(());
        }
        let set = {
            let mut slot = self.pool_set.borrow_mut();
            match &*slot {
                Some(s) => s.clone(),
                None => {
                    let s = crate::gfx::track_residency_set(
                        self.dev
                            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
                            .map_err(|e| e.localizedDescription().to_string())?,
                    );
                    *slot = Some(s.clone());
                    s
                }
            }
        };
        let Some(_changes) = crate::gfx::RESIDENCY.changes() else {
            return Err("GPU residency has stopped".into());
        };
        let mut to_add: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>> = Vec::new();
        for b in buffers.iter().filter(|b| b.pool && !b.is_resident()) {
            to_add.push(NonNull::from(ProtocolObject::from_ref(&*b.buf)));
            b.is_resident.store(true, Ordering::Relaxed);
            *b.resident.borrow_mut() = Some(set.clone());
            self.count(|c| c.added += 1);
        }
        let committed = !to_add.is_empty();
        if committed {
            if let Some(ptr) = NonNull::new(to_add.as_mut_ptr()) {
                // SAFETY: `to_add` holds valid non-null `MTLAllocation` pointers for `buffers`.
                unsafe { set.addAllocations_count(ptr, to_add.len()) };
            }
            set.commit();
            let mut ids = self.pool_set_ids.borrow_mut();
            let set_ids = std::sync::Arc::make_mut(&mut *ids);
            for alloc in &to_add {
                set_ids.insert(alloc.as_ptr() as *const () as usize);
            }
        }
        // Detach: skip queue attach; request after each commit (attached set → every submit needs all of it).
        let first_on_queue = !queue.1.replace(true);
        if self.residency_detach {
            if committed || first_on_queue {
                residency_timed("request", Some(&set), || set.requestResidency());
                self.count(|c| c.requests += 1);
            }
        } else if first_on_queue {
            queue.0.addResidencySet(&set);
            crate::mtl4::mirror_add_residency(queue, &set);
            self.count(|c| c.queues += 1);
        }
        Ok(())
    }

    fn gpu_address(&self, b: &Buffer, title: *const u8) -> u64 {
        b.gpu_address_at(title)
    }

    fn name_pipeline(&self, p: &Pipeline, name: &str) {
        if self.trace_fails
            || self.gate_stats.is_some()
            || self.pass_timing.is_some()
            || crate::gfx::indirect_trace().is_some()
            || !self.side_programs.is_empty()
        {
            let key = Retained::as_ptr(&p.0) as *const u8 as usize;
            self.pipe_names.borrow_mut().insert(key, name.to_string());
        }
    }

    fn create_compute_pipeline(&self, dxil: &[u8]) -> Result<Pipeline, String> {
        Ok(Pipeline(
            self.compiler()?.compute(dxil, None)?,
            self.static_samplers(None)?,
            false,
            false,
            None,
        ))
    }

    fn create_compute_pipeline_with(
        &self,
        dxil: &[u8],
        layout: &RootLayout,
    ) -> Result<Pipeline, String> {
        Ok(Pipeline(
            self.compiler()?.compute(dxil, Some(layout))?,
            self.static_samplers(Some(layout))?,
            crate::msc::effective_bounds_checked(dxil, Some(layout)),
            layout.uses_hw_rt,
            layout.tlas_root_offset,
        ))
    }

    /// Converted and compiled on a `pipeline-compile` thread, so pipelines put off past `wait`
    /// are made side by side while the frame goes on.
    fn create_compute_pipeline_within(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        wait: std::time::Duration,
    ) -> Result<Option<Pipeline>, String> {
        let made = within(&self.compiling, compile_key(dxil, layout), wait, compute_offlock(), || {
            let (compiler, dxil, layout) = (self.compiler()?, dxil.to_vec(), layout.cloned());
            Ok(move || compiler.compute(&dxil, layout.as_ref()))
        })?;
        made.map(|state| {
            Ok(Pipeline(
                state?,
                self.static_samplers(layout)?,
                crate::msc::effective_bounds_checked(dxil, layout),
                layout.is_some_and(|l| l.uses_hw_rt),
                layout.and_then(|l| l.tlas_root_offset),
            ))
        })
        .transpose()
    }

    fn submit(&self, queue: &Queue, work: &Submission<'_, Self>) -> Result<(), String> {
        use crate::resources::{Pass, PassSubmission};
        self.submit_passes(
            queue,
            &PassSubmission {
                waits: work.waits,
                passes: &[Pass::Compute(work.dispatches)],
                signals: work.signals,
            },
        )
        .map_err(|e| e.to_string())
    }

    fn wait(&self, fence: &Fence, value: u64, timeout_ms: u64) -> bool {
        let Some((event, raw)) = fence.encode_wait(value) else {
            return true;
        };
        if event.signaledValue() < raw {
            crate::gfx::async_encode::drain();
            if crate::mtl4::mtl4_enabled() {
                crate::gfx::flush_other_mtl4_open_batches_by_id(0);
            }
        }
        event.waitUntilSignaledValue_timeoutMS(raw, timeout_ms)
    }

    fn signal(&self, fence: &Fence, value: u64) {
        self.sync_device().signal(fence, value);
    }

    fn completed(&self, fence: &Fence) -> u64 {
        self.sync_device().completed(fence)
    }

    fn blocker(&self, fence: &Fence, value: u64) -> Option<Box<dyn FnOnce(u64) -> bool>> {
        self.sync_device().blocker(fence, value)
    }
}

impl<D: std::borrow::Borrow<Dev>> SyncDevice<D> {
    pub fn signal(&self, fence: &Fence, value: u64) {
        let mut s = fence.1.lock().unwrap_or_else(|e| e.into_inner());
        s.gc_and_completed();
        let can_advance_in_place = s.epochs.len() == 1
            && s.epochs.back().is_some_and(|ep| {
                let raw = value.saturating_add(ep.offset);
                ep.event.signaledValue() <= raw
            });
        if can_advance_in_place {
            let ep = s.epochs.back_mut().unwrap();
            let raw = value.saturating_add(ep.offset);
            if ep.event.signaledValue() < raw {
                ep.event.setSignaledValue(raw);
            }
            ep.last_target = ep.last_target.max(value);
            ep.waiters.retain(|&w| w > value);
        } else {
            fence.2.store(false, Ordering::Release);
            while !s.epochs.is_empty() {
                s.retire_active_waiters();
                s.epochs.pop_back();
            }
            if let Some(ev) = self.dev.borrow().newSharedEvent() {
                let ev = crate::gfx::track_event(ev);
                ev.setSignaledValue(value);
                s.epochs.push_back(FenceEpoch {
                    event: ev,
                    offset: 0,
                    first_target: value,
                    last_target: value,
                    waiters: Vec::new(),
                });
            }
        }
        s.carry_waiters.retain(|(ev, raw, want)| {
            if value >= *want {
                if ev.signaledValue() < *raw {
                    ev.setSignaledValue(*raw);
                }
                false
            } else {
                ev.signaledValue() < *raw
            }
        });
    }

    pub fn completed(&self, fence: &Fence) -> u64 {
        if crate::mtl4::has_any_open_batch() {
            let ev_ptr = Retained::as_ptr(&fence.0) as *const () as usize;
            let any_event = !fence.2.load(Ordering::Acquire);
            crate::mtl4::flush_mtl4_open_batches_for_event_if_stale(
                ev_ptr,
                any_event,
                crate::mtl4::mtl4_batch_poll_stale_us(),
            );
        }
        if fence.2.load(Ordering::Acquire) {
            let raw = fence.0.signaledValue();
            if raw < (1 << 62) {
                return raw;
            }
        }
        fence
            .1
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gc_and_completed()
    }

    pub fn blocker(&self, fence: &Fence, value: u64) -> Option<Box<dyn FnOnce(u64) -> bool>> {
        let Some((event, raw)) = fence.encode_wait(value) else {
            return Some(Box::new(|_| true));
        };
        Some(Box::new(move |ms| {
            if event.signaledValue() < raw {
                crate::gfx::async_encode::drain();
                if crate::mtl4::mtl4_enabled() {
                    crate::gfx::flush_other_mtl4_open_batches_by_id(0);
                }
            }
            event.waitUntilSignaledValue_timeoutMS(raw, ms)
        }))
    }
}

#[cfg(test)]
mod tests {
    /// `Alive::inert()` must never bump `EVICTED_GEN`, and dropping `Buffer::shallow_snapshot`
    /// must leave `EVICTED_GEN` unchanged while dropping a real `Buffer` increments it once.
    #[test]
    fn alive_inert_and_buffer_shallow_snapshot_never_bump_evicted_gen() {
        let before = super::evicted_gen();
        let inert = super::Alive::inert();
        assert!(!inert.is_alive());
        inert.mark_dead();
        inert.mark_dead();
        assert_eq!(super::evicted_gen(), before);

        let live = super::Alive::new();
        assert!(live.is_alive());
        live.mark_dead();
        assert!(!live.is_alive());
        assert_eq!(super::evicted_gen(), before + 1);
        live.mark_dead();
        assert_eq!(super::evicted_gen(), before + 1);

        if let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice()
            && let Some(mtl_buf) = dev.newBufferWithLength_options(64, objc2_metal::MTLResourceOptions::StorageModeShared)
        {
            let base = mtl_buf.contents().as_ptr().cast::<u8>();
            let real = super::Buffer {
                buf: mtl_buf,
                base,
                len: 64,
                pool: false,
                _compute_pool_range: None,
                gpu: Default::default(),
                is_resident: Default::default(),
                alive: super::Alive::new(),
                resident: Default::default(),
                views: Default::default(),
            };
            let gen_before_snap = super::evicted_gen();
            let snap = real.shallow_snapshot();
            assert!(!snap.alive.is_alive());
            drop(snap);
            assert_eq!(
                super::evicted_gen(),
                gen_before_snap,
                "dropping Buffer::shallow_snapshot must not bump EVICTED_GEN"
            );
            drop(real);
            assert_eq!(
                super::evicted_gen(),
                gen_before_snap + 1,
                "dropping real Buffer must still bump EVICTED_GEN once"
            );
        }
    }

    /// The window switch needs the converter's unaligned typed buffers; without them it is off.
    #[test]
    fn texbuf_window_needs_unaligned_typed_buffers() {
        assert!(super::texbuf_window_on(true, true));
        assert!(!super::texbuf_window_on(true, false));
        assert!(!super::texbuf_window_on(false, true));
        assert!(!super::texbuf_window_on(false, false));
    }

    /// A compute pipeline's crash memo is apart with a converter target, and as before without
    /// one, so default runs keep what earlier runs remembered (#745).
    #[test]
    fn the_crash_key_holds_the_converter_target() {
        let dxil = &b"dxil"[..];
        assert_eq!(super::crash_key(dxil, None), crate::disk::key(&[dxil]));
        let apple9 = super::crash_key(dxil, Some("min-gpu-family 1009 macos 26.0.0"));
        assert_ne!(apple9, super::crash_key(dxil, None));
        assert_ne!(apple9, super::crash_key(dxil, Some("min-gpu-family 1010 macos 26.0.0")));
    }

    /// `blocker` sleeps in the kernel until another thread signals the fence's event, times
    /// out when nothing does, and is satisfied at once for a value already reached.
    #[test]
    fn blocker_waits_for_the_event_without_polling() {
        let Ok(metal) = Metal::new() else { return };
        let fence = metal.create_fence(0).unwrap();
        let t = std::time::Instant::now();
        assert!(!metal.blocker(&fence, 5).unwrap()(30), "nothing signals it");
        assert!(t.elapsed() >= std::time::Duration::from_millis(25));

        struct SendEvent(Retained<ProtocolObject<dyn MTLSharedEvent>>);
        // SAFETY: `MTLSharedEvent` may be signalled from any thread.
        unsafe impl Send for SendEvent {}
        let event = SendEvent(fence.0.clone());
        let block = metal.blocker(&fence, 5).unwrap();
        let t = std::time::Instant::now();
        let signaller = std::thread::spawn(move || {
            let event = event;
            std::thread::sleep(std::time::Duration::from_millis(60));
            event.0.setSignaledValue(5);
        });
        assert!(block(5000), "woken by the signal");
        let waited = t.elapsed();
        assert!(waited >= std::time::Duration::from_millis(50) && waited < std::time::Duration::from_secs(2), "{waited:?}");
        signaller.join().unwrap();
        assert!(metal.blocker(&fence, 5).unwrap()(0), "already reached");
    }

    /// Every queue `create_queue` makes is counted (#20).
    #[test]
    fn command_queues_are_counted() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let before = queues_made();
        let _queues = [metal.create_queue().unwrap(), metal.create_queue().unwrap()];
        assert!(queues_made() >= before + 2);
    }

    /// Pipeline compiles run below the title's threads: Metal's compiler service takes the QoS of
    /// the thread that asks, and a pool at the default priority starved the frame (#605).
    #[test]
    fn pipeline_compiles_run_at_the_lowest_default_priority() {
        let (tx, rx) = std::sync::mpsc::channel();
        compile_later(Box::new(move || {
            let _ = tx.send((
                std::thread::current().name().map(str::to_owned),
                baremetal_platform::thread::current_qos(),
            ));
        }));
        let (name, qos) = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a compile thread ran the job");
        assert_eq!(name.as_deref(), Some("pipeline-compile"));
        assert_eq!(qos, (baremetal_platform::thread::QOS_CLASS_DEFAULT, -15));
    }

    use super::*;
    use crate::backend::{Dispatch, RootArgs};
    use crate::mem::{Region, page_size};

    /// `dst[i] = src[i] * k.x + k.y` for `numthreads(64)`, root signature
    /// `RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)` (the `--demo` shader, compiled by dxc;
    /// our own HLSL, not a title shader).
    const AFFINE: &[u8] = include_bytes!("../tests/affine.dxil");
    const N: usize = 4096;

    fn backend() -> Option<Metal> {
        if !std::path::Path::new(crate::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
        {
            crate::msc::skip_or_fail("Metal Shader Converter not installed");
            return None;
        }
        Metal::for_shader_test()
    }

    /// Three arrays in one zero-copy buffer: a, b, c.
    struct Mem {
        region: Region,
        buf: Buffer,
        part: usize,
    }

    impl Mem {
        fn new(m: &Metal) -> Mem {
            let part = (N * 4).next_multiple_of(page_size());
            let region = Region::new(3 * part, None).unwrap();
            let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
            Mem { region, buf, part }
        }
        fn at(&self, i: usize) -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { self.region.ptr.add(i * self.part).cast() }
        }
        fn gpu(&self, m: &Metal, i: usize) -> u64 {
            m.gpu_address(&self.buf, self.at(i).cast())
        }
        fn set(&self, i: usize, f: impl Fn(usize) -> u32) {
            // SAFETY: the GPU is idle or not yet submitted when tests call this.
            (0..N).for_each(|j| unsafe { self.at(i).add(j).write_volatile(f(j)) });
        }
        fn get(&self, i: usize, j: usize) -> u32 {
            // SAFETY: tests read after the fence wait.
            unsafe { self.at(i).add(j).read_volatile() }
        }
    }

    /// `out = in * mul + add` over a root signature of constants, SRV, UAV.
    fn step<'a>(
        m: &Metal,
        p: &'a Pipeline,
        mem: &'a Mem,
        (src, dst): (usize, usize),
        (mul, add): (u32, u32),
    ) -> Dispatch<'a, Metal> {
        Dispatch {
            pipeline: p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(mem.gpu(m, src))
                .address(mem.gpu(m, dst)),
            resources: vec![&mem.buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: crate::backend::BarrierBefore::Required,
        }
    }

    /// `event_drained_seq` must keep `.3` monotonic across event → fence → event, and
    /// `signal_event_gpu` must still commit when `fence_started`.
    #[test]
    fn pending_event_seq_monotonic_across_fence_drain() {
        let Ok(m) = Metal::new() else { return };
        let q = m.create_queue().unwrap();
        q.1.set(true);

        assert_eq!(q.next_event_seq(), 1);
        assert_eq!(q.pending_event_seq(), 1);
        q.mark_event_drained(1);
        assert_eq!(q.3.get(), 1, "must not reset shared-event counter");
        assert_eq!(q.pending_event_seq(), 0);

        assert_eq!(q.next_event_seq(), 2);
        assert_eq!(q.pending_event_seq(), 2);
        q.mark_event_drained(2);
        assert_eq!(q.3.get(), 2);
        assert_eq!(q.pending_event_seq(), 0);

        let _ = q.queue_fence(&m.dev).expect("queue fence");
        q.set_fence_started(true);
        let ev = crate::gfx::track_event(m.dev.newSharedEvent().expect("shared event"));
        assert_eq!(
            q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 1),
            SignalEventOutcome::Signaled,
            "fence-started path must commit a signal CB"
        );
        let start = std::time::Instant::now();
        while ev.signaledValue() < 1 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "signal_event_gpu did not raise the event"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// `BAREMETAL_QUEUE_FENCE_ORDER`: four consecutive single-CB submits on one ordered queue, with
    /// no D3D12 fence waits between them, stay ordered by the persistent queue fence (compute and
    /// a render clear), and produce exact output bytes.
    #[test]
    fn queue_fence_order_two_cbs_preserve_compute_and_render_order() {
        use crate::resources::{ClearRect, Format, GraphicsBackend, Pass, PassSubmission, ResourceBackend, TextureDesc};
        let Some(m) = backend() else { return };
        if !sets_supported(&m.dev) {
            return;
        }
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        assert!(q.is_ordered(), "heap sets must order the queue");
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mem = Mem::new(&m);
        mem.set(0, |i| i as u32);
        mem.set(1, |_| 0);
        mem.set(2, |_| 0);
        let target = m
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 4, 4)
            })
            .unwrap();
        let rects = [ClearRect { left: 0, top: 0, right: 4, bottom: 4 }];

        // CB1: b = 2a + 1
        let d1 = [step(&m, &p, &mem, (0, 1), (2, 1))];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d1)], signals: &[] },
        )
        .unwrap();
        // CB2: c = 3b
        let d2 = [step(&m, &p, &mem, (1, 2), (3, 0))];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d2)], signals: &[] },
        )
        .unwrap();
        // CB3: render clear (orders after prior compute via the persistent fence)
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::ClearColorRects {
                    target: &target,
                    color: [0.0, 1.0, 0.0, 1.0],
                    rects: &rects,
                }],
                signals: &[],
            },
        )
        .unwrap();
        // CB4: b = c * 1 (reads CB2's c); final CPU wait only
        let d4 = [step(&m, &p, &mem, (2, 1), (1, 0))];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d4)], signals: &[(&done, 1)] },
        )
        .unwrap();
        assert!(m.wait(&done, 1, 5000));
        assert_eq!(q.order_state().1, 0, "fence-ordered CBs must not raise the queue shared event");
        assert!(q.fence_started(), "persistent fence should have been updated");
        for j in 0..N {
            let a = j as u32;
            assert_eq!(mem.get(2, j), 3 * (2 * a + 1), "c[{j}]");
            assert_eq!(mem.get(1, j), 3 * (2 * a + 1), "b[{j}] after final copy");
        }
        let mut pixels = vec![0u8; 4 * 4 * 4];
        m.read_texture(&target, 0, 0, &mut pixels, 4 * 4, 0);
        assert_eq!(&pixels[..4], &[0, 255, 0, 255], "render clear must have run after prior CBs");
    }

    /// `BAREMETAL_SIDE_QUEUE` (#745 C5.1): a compute pass that the next pass does not wait for
    /// runs on a second queue, beside that pass; the pass after the next barrier reads what it
    /// wrote, and the submission's fence signal follows it too.
    #[test]
    fn a_pass_on_the_second_queue_is_done_by_the_next_barrier() {
        use crate::resources::{GraphicsBackend, Pass, PassSubmission};
        let Some(m) = backend() else { return };
        let m = m.with_side_queue(&["00000000C51C51C5"]);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        m.name_pipeline(&p, "compute 00000000c51c51c5 by thread counts");
        let mem = Mem::new(&m);
        for round in 0..8u32 {
            mem.set(0, |i| i as u32 + round);
            mem.set(1, |_| 0);
            mem.set(2, |_| 0);
            // b = 2a + 1, moved: the next pass is in its wave.
            let moved = [step(&m, &p, &mem, (0, 1), (2, 1))];
            // c = 5a, beside it on the first queue; stays, a barrier follows it.
            let beside = [Dispatch {
                barrier_before: crate::backend::BarrierBefore::None,
                ..step(&m, &p, &mem, (0, 2), (5, 0))
            }];
            // c = 3b, after the barrier.
            let after = [step(&m, &p, &mem, (1, 2), (3, 0))];
            // b = b * 1, alone at the end: nothing after it to run beside, so it stays.
            let last = [step(&m, &p, &mem, (1, 1), (1, 0))];
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[
                        Pass::Compute(&moved),
                        Pass::Compute(&beside),
                        Pass::Compute(&after),
                        Pass::Compute(&last),
                    ],
                    signals: &[(&done, u64::from(round) + 1)],
                },
            )
            .unwrap();
            assert!(m.wait(&done, u64::from(round) + 1, 5000), "round {round} did not complete");
            for j in 0..N {
                let a = j as u32 + round;
                assert_eq!(mem.get(1, j), 2 * a + 1, "round {round}: b[{j}]");
                assert_eq!(
                    mem.get(2, j),
                    3 * (2 * a + 1),
                    "round {round}: c[{j}] read b before the second queue wrote it"
                );
            }
        }
        assert_eq!(m.side_passes(), 8, "one pass a round moves");
    }

    /// The D3D12 pattern of the title: queue A dispatches and signals fence N; queue B waits for N
    /// and dispatches over the same memory; the CPU waits. B is submitted first, so it is the fence
    /// and not the submission order that makes the result right.
    #[test]
    fn queue_b_waits_for_queue_a_over_the_same_buffer() {
        let Some(m) = backend() else { return };
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let (qa, qb) = (m.create_queue().unwrap(), m.create_queue().unwrap());
        let fence = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mem = Mem::new(&m);
        mem.set(0, |i| i as u32);

        // B: c = b * 3, after fence reaches 7; signals `done` 1.
        let b_work = [step(&m, &p, &mem, (1, 2), (3, 0))];
        m.submit(
            &qb,
            &Submission {
                waits: &[(&fence, 7)],
                dispatches: &b_work,
                signals: &[(&done, 1)],
            },
        )
        .unwrap();
        assert!(!m.wait(&done, 1, 50), "B ran before A signalled");
        assert_eq!(m.completed(&fence), 0);

        // A: b = a * 2 + 1; signals fence 7.
        let a_work = [step(&m, &p, &mem, (0, 1), (2, 1))];
        m.submit(
            &qa,
            &Submission {
                waits: &[],
                dispatches: &a_work,
                signals: &[(&fence, 7)],
            },
        )
        .unwrap();
        assert!(m.wait(&done, 1, 5000), "timed out");
        assert!(m.completed(&fence) >= 7);
        let ok = (0..N).all(|i| mem.get(2, i) == (i as u32 * 2 + 1) * 3);
        assert!(ok, "c[i] must be (a[i]*2+1)*3");
    }

    /// `ID3D12Fence::Signal` from the CPU releases a queue that waits (a title Signal / `hold.rs`).
    #[test]
    fn cpu_signal_releases_a_waiting_queue() {
        let Some(m) = backend() else { return };
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        let (gate, done) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mem = Mem::new(&m);
        mem.set(0, |i| i as u32);
        let w = [step(&m, &p, &mem, (0, 1), (5, 7))];
        m.submit(
            &q,
            &Submission {
                waits: &[(&gate, 1)],
                dispatches: &w,
                signals: &[(&done, 1)],
            },
        )
        .unwrap();
        assert!(!m.wait(&done, 1, 50));
        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5000));
        assert!((0..N).all(|i| mem.get(1, i) == i as u32 * 5 + 7));
    }

    /// Many submissions in flight over several queues, chained by fence values, one CPU wait: a
    /// frame's worth of the pattern above (35 submissions, alternating queues, `x = x * 1 + 1`).
    #[test]
    fn many_submissions_in_flight_one_wait() {
        let Some(m) = backend() else { return };
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        const SUBS: u64 = 64;
        let queues: Vec<_> = (0..4).map(|_| m.create_queue().unwrap()).collect();
        let chain = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mem = Mem::new(&m);
        mem.set(0, |_| 0);
        // Ping-pong between arrays 0 and 1: each step adds 1 to what the previous step wrote.
        let works: Vec<_> = (0..SUBS)
            .map(|s| {
                let (src, dst) = if s % 2 == 0 { (0, 1) } else { (1, 0) };
                [step(&m, &p, &mem, (src, dst), (1, 1))]
            })
            .collect();
        let t = std::time::Instant::now();
        // In order (a queue runs its command buffers in order, so reversing would deadlock): only the
        // fence makes queue k+1 wait for queue k.
        for s in 0..SUBS {
            let waits = [(&chain, s)];
            let signals = [(&chain, s + 1)];
            m.submit(
                &queues[s as usize % queues.len()],
                &Submission {
                    waits: &waits,
                    dispatches: &works[s as usize],
                    signals: &signals,
                },
            )
            .unwrap();
        }
        assert!(
            m.wait(&chain, SUBS, 10_000),
            "timed out at {}",
            m.completed(&chain)
        );
        eprintln!(
            "{SUBS} dependent submissions over 4 queues: {:?}",
            t.elapsed()
        );
        // SUBS is even: the last write is array 0.
        assert!((0..N).all(|i| mem.get(0, i) == SUBS as u32));
    }

    /// The heaps' sets are the default from 24 GiB (a Series S world run holds ~12.5 GB in its
    /// heap sets) and the pool's queue set from 48 GiB; `heap` forces the heaps' sets alone on any
    /// Mac, `0` names everything per encoder and `1` adds the pool's queue set above 16 GiB.
    #[test]
    fn the_default_residency_mode_follows_the_macs_memory() {
        const GIB: u64 = 1 << 30;
        assert_eq!(residency_mode(None, true, 18 * GIB), (false, false));
        assert_eq!(residency_mode(None, true, 24 * GIB), (true, false));
        assert_eq!(residency_mode(None, true, 32 * GIB), (true, false));
        assert_eq!(residency_mode(None, true, 48 * GIB), (true, true));
        assert_eq!(residency_mode(None, false, 64 * GIB), (false, false));
        assert_eq!(residency_mode(Some("heap"), true, 16 * GIB), (true, false));
        assert_eq!(residency_mode(Some("heap"), false, 16 * GIB), (false, false));
        assert_eq!(residency_mode(Some("0"), true, 64 * GIB), (false, false));
        assert_eq!(residency_mode(Some("1"), true, 16 * GIB), (true, false));
        assert_eq!(residency_mode(Some("1"), true, 24 * GIB), (true, true));
        assert!(physical_memory() >= GIB);
    }

    #[test]
    fn missing_msc_returns_error_instead_of_panicking() {
        let mut m = Metal::new().expect("Metal device available on macOS");
        m.msc = crate::msc::Msc::open("/nonexistent/libmetalirconverter.dylib").map(std::sync::Arc::new);
        // Non-shader operations still succeed without MSC.
        let q = m.create_queue().unwrap();
        let f = m.create_fence(0).unwrap();
        m.signal(&f, 1);
        assert_eq!(m.completed(&f), 1);
        drop(q);
        // Shader conversion returns an Err instead of panicking.
        assert!(m.create_compute_pipeline(AFFINE).is_err());
    }

    #[test]
    fn recommended_working_set_is_nonzero_on_real_hardware() {
        let m = Metal::new().expect("Metal device available on macOS");
        assert!(m.recommended_working_set() > 0);
    }

    /// A pipeline still compiling when the wait ends is not an error: the same call later picks
    /// it up, and nothing is compiled twice.
    #[test]
    fn a_pipeline_still_compiling_is_picked_up_later() {
        let Some(m) = backend() else { return };
        let none = std::time::Duration::ZERO;
        let (tx, rx) = std::sync::mpsc::channel();
        m.compiling.borrow_mut().insert(compile_key(AFFINE, None), (rx, Default::default()));
        assert!(m.create_compute_pipeline_within(AFFINE, None, none).unwrap().is_none());
        // Not waited for again, whatever the frame has left.
        let asked = std::time::Instant::now();
        assert!(m.create_compute_pipeline_within(AFFINE, None, std::time::Duration::from_secs(30)).unwrap().is_none());
        assert!(asked.elapsed() < std::time::Duration::from_secs(10));
        tx.send(crate::archive::Sendable(m.compiler().unwrap().compute(AFFINE, None))).unwrap();
        assert!(m.create_compute_pipeline_within(AFFINE, None, none).unwrap().is_some());
        assert!(m.compiling.borrow().is_empty());
        // One nothing has started is compiled on its own thread and waited for.
        let other = include_bytes!("../tests/fixtures/heap_rw.dxil");
        assert!(m.create_compute_pipeline_within(other, None, std::time::Duration::MAX).unwrap().is_some());
        assert!(m.compiling.borrow().is_empty());
    }

    /// A fence rewound to 0 on the CPU or GPU and signalled to 1 again keeps waiting for each new
    /// command buffer even though `MTLSharedEvent.signaledValue` only increases.
    #[test]
    fn rewound_and_repeated_fence_signals_order_work_across_cycles() {
        let Some(m) = backend() else { return };
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let (qa, qb) = (m.create_queue().unwrap(), m.create_queue().unwrap());
        let (gate, fence, done) = (
            m.create_fence(0).unwrap(),
            m.create_fence(5).unwrap(),
            m.create_fence(0).unwrap(),
        );
        assert_eq!(m.completed(&fence), 5);
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mem = Mem::new(&m);

        for round in 1..=2u32 {
            mem.set(0, |i| i as u32 + round);
            mem.set(1, |_| 0);
            mem.set(2, |_| 0);
            m.signal(&gate, 0);
            m.signal(&fence, 0);
            m.signal(&done, 0);
            assert_eq!(m.completed(&fence), 0, "round {round}: CPU rewind");

            let a_work = [step(&m, &p, &mem, (0, 1), (2, round))];
            let b_work = [step(&m, &p, &mem, (1, 2), (3, 0))];
            m.submit(
                &qa,
                &Submission {
                    waits: &[(&gate, 1)],
                    dispatches: &a_work,
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
            m.submit(
                &qb,
                &Submission {
                    waits: &[(&fence, 1)],
                    dispatches: &b_work,
                    signals: &[(&done, 1)],
                },
            )
            .unwrap();
            assert!(!m.wait(&fence, 1, 30), "round {round}: fence fired while gated");
            assert!(!m.wait(&done, 1, 30), "round {round}: consumer ran before producer");
            assert_eq!(m.completed(&fence), 0);

            m.signal(&gate, 1);
            assert!(m.wait(&done, 1, 5000), "round {round}: timed out");
            assert_eq!(m.completed(&fence), 1);
            assert!((0..N).all(|i| mem.get(2, i) == ((i as u32 + round) * 2 + round) * 3));
        }

        // Pipelined GPU rewind: Queue A rewinds `fence` to 0, then gated work signals 1 again.
        m.signal(&gate, 0);
        m.signal(&done, 0);
        mem.set(2, |_| 0);
        m.submit(&qa, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 0)] }).unwrap();
        let a_work = [step(&m, &p, &mem, (0, 1), (4, 1))];
        let b_work = [step(&m, &p, &mem, (1, 2), (2, 0))];
        m.submit(&qa, &Submission { waits: &[(&gate, 1)], dispatches: &a_work, signals: &[(&fence, 1)] }).unwrap();
        m.submit(&qb, &Submission { waits: &[(&fence, 1)], dispatches: &b_work, signals: &[(&done, 1)] }).unwrap();
        assert!(!m.wait(&done, 1, 30), "consumer skipped pipelined GPU rewind");
        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5000));
        assert!((0..N).all(|i| mem.get(2, i) == ((i as u32 + 2) * 4 + 1) * 2));

        // Consumer encodes Wait(1) before Producer queues Signal(0) then gated Signal(1):
        // Signal(0) must not wake Wait(1) prematurely, and Signal(1) must wake it across epochs.
        m.signal(&gate, 0);
        m.signal(&fence, 0);
        m.signal(&done, 0);
        mem.set(1, |_| 0);
        mem.set(2, |_| 0);
        let a_work = [step(&m, &p, &mem, (0, 1), (5, 3))];
        let b_work = [step(&m, &p, &mem, (1, 2), (2, 0))];
        m.submit(&qb, &Submission { waits: &[(&fence, 1)], dispatches: &b_work, signals: &[(&done, 1)] }).unwrap();
        m.submit(&qa, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 0)] }).unwrap();
        m.submit(&qa, &Submission { waits: &[(&gate, 1)], dispatches: &a_work, signals: &[(&fence, 1)] }).unwrap();
        assert!(!m.wait(&done, 1, 30), "Signal(0) woke pre-queued Wait(1) prematurely");
        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5000), "carried waiter did not wake on Signal(1)");
        assert!((0..N).all(|i| mem.get(2, i) == ((i as u32 + 2) * 5 + 3) * 2));
    }

    /// Bytes that are not a whole metallib (garbage, empty, or a library cut short as a damaged
    /// cache file would be) are an error, not a crash: the converter target check (`msc.rs`)
    /// counts a refused library this way (#49).
    #[test]
    fn load_library_rejects_bytes_that_are_not_a_metallib() {
        let Some(m) = crate::msc::test_resource(Metal::new()) else { return };
        assert!(super::load_library(&m.dev, b"not a metallib").is_err());
        assert!(super::load_library(&m.dev, &[]).is_err());
        let Some(msc) = crate::msc::test_resource(m.msc()) else { return };
        let (_, lib) = msc.convert(include_bytes!("../tests/affine.dxil"), None).unwrap();
        assert!(super::load_library(&m.dev, &lib[..lib.len() / 2]).is_err());
    }

    /// A library loads from memory: with no usable temporary folder it still loads, where the
    /// old path wrote each library to a file there first (#49).
    #[test]
    fn load_library_needs_no_temporary_file() {
        let Some(m) = crate::msc::test_resource(Metal::new()) else { return };
        let Some(msc) = crate::msc::test_resource(m.msc()) else { return };
        let (_, lib) = msc.convert(include_bytes!("../tests/affine.dxil"), None).unwrap();
        let missing = tempfile::tempdir().unwrap().path().join("gone");
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                // SAFETY: as below; this test thread is the only one that sets the variable.
                unsafe {
                    match self.0.take() {
                        Some(v) => std::env::set_var("TMPDIR", v),
                        None => std::env::remove_var("TMPDIR"),
                    }
                }
            }
        }
        let _restore = Restore(std::env::var_os("TMPDIR"));
        // SAFETY: the crate's tests run one at a time (`RUST_TEST_THREADS=1`), and macOS's
        // getenv/setenv take a lock, so no other thread reads a torn environment.
        unsafe { std::env::set_var("TMPDIR", &missing) };
        assert_eq!(std::env::temp_dir(), missing);
        let library = super::load_library(&m.dev, &lib).expect("loads without a temporary file");
        assert!(library.functionNames().count() > 0);
    }
}
