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
type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

fn pool_release_hold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_POOL_RELEASE_HOLD").as_deref() {
        Ok("1") | Ok("check") => true,
        _ => false,
    })
}

pub struct Metal {
    pub(crate) dev: Dev,
    /// Opened at creation when installed; shader compilation reports the error if absent.
    pub(crate) msc: Result<std::sync::Arc<Msc>, String>,
    /// Heap residency by `MTLResidencySet` (macOS 15+); off = `useResource` per encoder.
    pub(crate) residency_sets: bool,
    /// The title's pool buffers in one set on every queue too (`VICTORY_METAL_RESIDENCY_SETS=1`);
    /// off = named by the encoders that use them.
    pub(crate) pool_sets: bool,
    /// The set of the title's pool buffers, made when the first one is.
    pool_set: std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLResidencySet>>>>,
    /// What the encoders did to make buffers resident, for the tests and the frame line.
    pub(crate) counts: std::cell::Cell<ResidencyCounts>,
    /// Compiled pipelines kept across runs, opened at the first pipeline (when the cache folder is set).
    pub(crate) archive: std::cell::OnceCell<Option<std::sync::Arc<crate::archive::Archive>>>,
    /// Compute pipelines being made on threads of their own (`create_compute_pipeline_within`),
    /// by their DXIL and layout.
    compiling: Compiling<Result<ComputeState, String>>,
    /// As `compiling`, the render and mesh pipelines (`create_render_pipeline_within`).
    pub(crate) compiling_render: Compiling<Result<(crate::gfx::RenderState, Option<crate::gfx::MeshDispatch>), String>>,
    /// `VICTORY_TRACE_GPU_FAILS`: label command buffers and encoders, report failures with them.
    pub(crate) trace_fails: bool,
    /// Whether traced command buffers are also made with encoder execution status: not with
    /// `VICTORY_TRACE_GPU_FAILS=names`, which keeps the labels and reports without changing how
    /// the GPU runs the work (the status option hid a hang that untraced runs showed).
    pub(crate) encoder_status: bool,
    /// The most passes of a submission in one command buffer (`VICTORY_PASSES_PER_BUFFER`;
    /// default 0: no limit).
    pub(crate) passes_per_buffer: usize,
    /// `VICTORY_METAL_REQUEST_RESIDENCY=1`: each heap's set asks to stay resident between the
    /// command buffers that use it (`requestResidency` after each commit), instead of being made
    /// resident again for each one.
    pub(crate) request_residency: bool,
    /// Gate all consecutive records of one `ExecuteIndirect` in a single compute dispatch
    /// (`VICTORY_GATE_BATCH`; default on, `0` restores one gate per record).
    pub(crate) gate_batch: bool,
    /// Command buffers `submit_passes` committed.
    pub(crate) committed: std::cell::Cell<u64>,
    /// `VICTORY_ENCODE=parallel`: encode submission pieces on workers; commit stays ordered.
    pub(crate) encode_parallel: bool,
    /// When set, encoded CBs after the lead wait in [`Self::pending_commits`] until a burst flush.
    pub(crate) defer_commits: std::cell::Cell<bool>,
    /// True once the first CB of the current burst has been committed (GPU is fed).
    pub(crate) burst_lead_committed: std::cell::Cell<bool>,
    /// Encoded command buffers waiting for a burst flush (retain + optional latency stamp).
    #[allow(clippy::type_complexity)]
    pub(crate) pending_commits: std::cell::RefCell<
        Vec<(
            Retained<ProtocolObject<dyn MTLCommandBuffer>>,
            Option<std::sync::Arc<std::sync::OnceLock<std::time::Instant>>>,
        )>,
    >,
    /// Wall time of the last real `commit()` (for `feed_gap`).
    pub(crate) last_commit_at: std::cell::Cell<Option<std::time::Instant>>,
    /// Pipeline state pointer to name, kept only when tracing.
    pub(crate) trace_enc: std::cell::RefCell<Vec<String>>,
    /// Tracing: the gate buffers of the indirect dispatches encoded since the last commit.
    pub(crate) trace_args: std::cell::RefCell<Vec<(String, usize, usize)>>,
    pub(crate) pipe_names: std::cell::RefCell<std::collections::HashMap<usize, String>>,
    /// The kernel that gates `ExecuteIndirect` records by a count (`gfx.rs`), made at first use.
    pub(crate) gate:
        std::cell::OnceCell<Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>>,
    /// `VICTORY_TRACE_GATE=1`: the gates of dispatch records also keep, in this shared buffer, the
    /// largest record each let run and each stopped (`gfx.rs`, `GATE`), logged once a second.
    #[allow(clippy::type_complexity)]
    pub(crate) gate_stats: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, std::cell::Cell<f64>)>,
    /// `VICTORY_TRACE_GATE=1`: the dispatches encoded since the last commit (`gfx.rs`, `CB_PIPES`).
    pub(crate) cb_pipes: std::cell::RefCell<Vec<crate::gfx::CbDispatch>>,
    /// `VICTORY_TRACE_GATE=1`: what the host said each fill about to be encoded writes, by the
    /// fill's pointer (`ComputeBackend::note_fill`), and the fills encoded since the last commit.
    pub(crate) fill_notes: std::cell::RefCell<std::collections::HashMap<usize, String>>,
    pub(crate) cb_fills: std::cell::RefCell<Vec<String>>,
    /// What heaps let go (resources, views, and dropped heaps), kept until the command buffers
    /// made before have finished, with the work mark then (`gfx.rs`, `Metal::keep_until_done`).
    pub(crate) kept_until_done: crate::gfx::KeptQueue,
    /// Every sampler made, by descriptor: a heap entry holds only the sampler's ID, which Metal
    /// hands to a new sampler once the old one is freed. Few distinct descriptors exist.
    #[allow(clippy::type_complexity)]
    pub(crate) samplers: std::cell::RefCell<
        Vec<(crate::resources::SamplerDesc, Retained<ProtocolObject<dyn MTLSamplerState>>)>,
    >,
    /// `VICTORY_INDIRECT_COMMANDS=1`: coalesce compatible direct compute runs into one ICB execute.
    pub(crate) indirect_commands: bool,
    /// Reused compute ICBs (`icb::IcbPool`) — avoid `newIndirectCommandBuffer` every run.
    pub(crate) icb_pool: crate::icb::IcbPool,
    /// ICB executes formed (`L ≥ 2`); reset only by process lifetime / tests that read then clear.
    pub(crate) icb_runs: std::cell::Cell<u64>,
    /// Direct compute commands folded into those ICB executes.
    pub(crate) icb_cmds: std::cell::Cell<u64>,
    /// Queue for GPU detile blits (`upload_texture_runs`).
    pub(crate) blit_q: std::cell::OnceCell<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    /// Open detile command buffer: encode many uploads; `flush_texture_uploads` commits (no CPU wait).
    pub(crate) blit_cb: std::cell::RefCell<
        Option<(
            Retained<ProtocolObject<dyn MTLCommandBuffer>>,
            Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
        )>,
    >,
    /// Wrappers kept until the open blit CB completes.
    pub(crate) blit_keep: std::cell::RefCell<Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
    /// Last committed detile CB (CPU wait in `finish_texture_uploads` for tests/copy-back).
    pub(crate) blit_last: std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>,
    /// Shared event: detile CB signals, title CB waits (`await_texture_uploads`).
    pub(crate) blit_event: std::cell::OnceCell<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    /// Next signal value for `blit_event` (0 = nothing pending for title wait).
    pub(crate) blit_signal: std::cell::Cell<u64>,
    /// Value the next title CB must wait for (0 = none).
    pub(crate) blit_wait: std::cell::Cell<u64>,
    /// Removal-only residency commits deferred to present (Johnny 87102a0 mid-frame stall cut).
    #[allow(clippy::type_complexity)]
    pub(crate) pending_residency_removes: std::cell::RefCell<
        std::collections::HashMap<
            usize,
            (
                Retained<ProtocolObject<dyn MTLResidencySet>>,
                u64,
                *const std::cell::Cell<u64>,
            ),
        >,
    >,
    pub(crate) deferred_residency_removes: std::cell::Cell<u64>,
    pub(crate) present_frames: std::cell::Cell<u64>,
}

/// The most passes of a submission in one command buffer unless `VICTORY_PASSES_PER_BUFFER` says
/// otherwise: no limit (0), the whole submission in one, until other Macs than the one it was
/// measured on (an M4 Pro) have run the split. 1 is the safest value there; see
/// docs/native-host.md.
const PASSES_PER_BUFFER: usize = 0;

type ComputeState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
/// Pipelines a `pipeline-compile` thread is making or has made, by what they are made of.
pub(crate) type Compiling<T> =
    std::cell::RefCell<std::collections::HashMap<[u8; 32], std::sync::mpsc::Receiver<crate::archive::Sendable<T>>>>;

/// Seconds since the first `Metal::new` (about process start), for the failure trace.
pub(crate) fn since_start() -> f64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// `VICTORY_TRACE_RESIDENCY=1`: times residency-set calls and command buffer commits. Each call over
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
    if !*ON.get_or_init(|| std::env::var("VICTORY_TRACE_RESIDENCY").is_ok_and(|v| v.trim() == "1")) {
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
    /// `requestResidency` calls on heaps' sets (`VICTORY_METAL_REQUEST_RESIDENCY`).
    pub requests: u64,
}

impl Metal {
    /// Whether residency sets are in use (macOS 15 and later, unless switched off).
    pub fn residency_sets(&self) -> bool {
        self.residency_sets
    }

    pub fn residency_counts(&self) -> ResidencyCounts {
        self.counts.get()
    }

    pub(crate) fn count(&self, f: impl FnOnce(&mut ResidencyCounts)) {
        let mut c = self.counts.get();
        f(&mut c);
        self.counts.set(c);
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
    pub(crate) Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub(crate) std::cell::Cell<u64>,
);
pub struct Fence(
    /// Initial shared event (kept for Epoch 0 and direct `Owed` test helpers).
    #[allow(dead_code)]
    pub(crate) Retained<ProtocolObject<dyn MTLSharedEvent>>,
    std::sync::Mutex<FenceState>,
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

impl Fence {
    pub(crate) fn new(
        event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        initial: u64,
    ) -> Fence {
        event.setSignaledValue(initial);
        let mut epochs = std::collections::VecDeque::with_capacity(2);
        epochs.push_back(FenceEpoch {
            event: event.clone(),
            offset: 0,
            first_target: initial,
            last_target: initial,
            waiters: Vec::new(),
        });
        Fence(
            event,
            std::sync::Mutex::new(FenceState {
                epochs,
                carry_waiters: Vec::new(),
            }),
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
);

/// A wrapped range of title memory.
pub struct Buffer {
    pub(crate) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) base: *const u8,
    /// Long-lived title pools can join the queue residency set. Host tables
    /// stay encoder-named so each command buffer retains their allocation.
    pub(crate) pool: bool,
    /// `buf.gpuAddress()`, asked once (0: not yet): fixed for the buffer's life, and a message
    /// send per heap entry otherwise.
    pub(crate) gpu: std::cell::Cell<u64>,
    /// The residency set it is in (so that dropping it leaves the set).
    pub(crate) resident: std::cell::RefCell<Option<Retained<ProtocolObject<dyn MTLResidencySet>>>>,
    /// Texture-buffer views by offset, fitted width, pixel format and writable usage. Metal's
    /// views retain `buf`, but `buf` does not retain them; the Rust owner is not a retain cycle.
    pub(crate) views: std::cell::RefCell<std::collections::HashMap<
        (usize, usize, usize, bool), Retained<ProtocolObject<dyn MTLTexture>>,
    >>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.views.get_mut().clear();
        if let Some(set) = self.resident.get_mut().take() {
            let Some(_changes) = crate::gfx::RESIDENCY.changes() else { return };
            set.removeAllocation(ProtocolObject::from_ref(&*self.buf));
            residency_timed("pool_commit", Some(&set), || set.commit());
        }
    }
}

impl Buffer {
    pub(crate) fn is_resident(&self) -> bool {
        self.resident.borrow().is_some()
    }
}

/// `MTLResidencySet` exists (macOS 15 and later).
fn sets_supported(dev: &Dev) -> bool {
    dev.respondsToSelector(objc2::sel!(newResidencySetWithDescriptor:error:))
}

/// The Mac's memory in bytes (`hw.memsize`), 0 if it cannot be read.
pub fn physical_memory() -> u64 {
    let (mut bytes, mut len) = (0u64, size_of::<u64>());
    // SAFETY: `hw.memsize` is a 64-bit value, written into `bytes`.
    let read = unsafe {
        libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut bytes).cast(), &mut len, std::ptr::null_mut(), 0)
    };
    if read == 0 { bytes } else { 0 }
}

/// `(the heaps' residency sets, the pool's set on the queues)` for `VICTORY_METAL_RESIDENCY_SETS`
/// (`asked`) on a Mac with `memory` bytes.
///
/// What a descriptor heap names is resident through the heap's own set, given to each command
/// buffer that uses the heap, so residency follows the frame. Naming it to every encoder with
/// `useResource` instead (`0`) cost the kernel about 155 ms per drawing render pass in GTA VI's
/// world, whose heap names 37,000 allocations. The title's pool buffers stay named by the
/// encoders that use them on Macs with at most 16 GiB (#8), even when sets are forced.
/// Adding a pool set to each queue pins title memory alongside the descriptor heaps.
///
/// Guess: the heaps' sets are safe from 32 GiB. The world's heap set holds 17 to 18 GB, more
/// than a 16 or 18 GB Mac has, and none has run it: until one has, a smaller Mac keeps
/// `useResource` unless `heap` asks for the sets.
fn residency_mode(asked: Option<&str>, supported: bool, memory: u64) -> (bool, bool) {
    match asked {
        Some("0") => (false, false),
        Some("heap") => (supported, false),
        Some(_) => (supported, supported && memory > 16 << 30),
        None => (supported && memory >= 32 << 30, false),
    }
}

impl Queue {
    /// The value the queue's order event has reached and the number of command buffers encoded
    /// with it: equal when every one of them has finished (0 and 0 when the host does not order).
    pub fn order_state(&self) -> (u64, u64) {
        (self.2.signaledValue(), self.3.get())
    }

    /// Metal command-queue pointer, for joining title queues to in-flight order waits.
    pub fn metal_id(&self) -> usize {
        Retained::as_ptr(&self.0) as *const u8 as usize
    }
}

impl Metal {
    /// The system GPU and the installed converter (`VICTORY_MSC_DYLIB` overrides its path).
    /// Succeeds even if the converter is not installed so non-shader Metal operations still work;
    /// shader pipeline creation returns the load error instead of panicking.
    pub fn new() -> Result<Metal, String> {
        let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let asked = std::env::var("VICTORY_METAL_RESIDENCY_SETS").ok();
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
                request_residency = std::env::var("VICTORY_METAL_REQUEST_RESIDENCY").is_ok_and(|v| v.trim() == "1"),
                "metal: residency of what descriptor heaps name (VICTORY_METAL_RESIDENCY_SETS: 0, heap or 1)"
            );
        });
        // Pipelines put off past a frame's budget compile side by side (`within`); Metal's
        // default is two at a time. macOS 13.3.
        if dev.respondsToSelector(objc2::sel!(setShouldMaximizeConcurrentCompilation:)) {
            dev.setShouldMaximizeConcurrentCompilation(true);
        }
        let gate_stats = std::env::var("VICTORY_TRACE_GATE")
            .is_ok_and(|v| v.trim() == "1")
            .then(|| dev.newBufferWithLength_options(4 * crate::gfx::GATE_STATS_WORDS, MTLResourceOptions::StorageModeShared))
            .flatten()
            .map(|b| {
                // SAFETY: a new shared buffer of that many bytes.
                unsafe { std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, 4 * crate::gfx::GATE_STATS_WORDS) };
                (b, std::cell::Cell::new(0.0))
            });
        let metal = Metal {
            dev,
            msc: Msc::try_open_default().map(std::sync::Arc::new),
            residency_sets,
            pool_sets,
            pool_set: Default::default(),
            counts: Default::default(),
            archive: Default::default(),
            compiling: Default::default(),
            compiling_render: Default::default(),
            trace_fails: {
                since_start();
                std::env::var_os("VICTORY_TRACE_GPU_FAILS").is_some()
            },
            encoder_status: std::env::var("VICTORY_TRACE_GPU_FAILS").map_or(true, |v| v.trim() != "names"),
            passes_per_buffer: std::env::var("VICTORY_PASSES_PER_BUFFER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(PASSES_PER_BUFFER),
            request_residency: std::env::var("VICTORY_METAL_REQUEST_RESIDENCY").is_ok_and(|v| v.trim() == "1"),
            // Default on: one gate dispatch per run of consecutive records. `VICTORY_GATE_BATCH=0`
            // keeps one gate and one small buffer per record (the pre-batch behaviour).
            gate_batch: std::env::var("VICTORY_GATE_BATCH").map_or(true, |v| v.trim() != "0"),
            committed: Default::default(),
            encode_parallel: crate::encode::parallel(),
            defer_commits: Default::default(),
            burst_lead_committed: Default::default(),
            pending_commits: Default::default(),
            last_commit_at: Default::default(),
            pipe_names: Default::default(),
            trace_enc: Default::default(),
            trace_args: Default::default(),
            gate: Default::default(),
            gate_stats,
            cb_pipes: Default::default(),
            fill_notes: Default::default(),
            cb_fills: Default::default(),
            kept_until_done: Default::default(),
            samplers: Default::default(),
            indirect_commands: crate::icb::env_enabled(),
            icb_pool: Default::default(),
            icb_runs: Default::default(),
            icb_cmds: Default::default(),
            blit_q: Default::default(),
            blit_cb: Default::default(),
            blit_keep: Default::default(),
            blit_last: Default::default(),
            blit_event: Default::default(),
            blit_signal: Default::default(),
            blit_wait: Default::default(),
            pending_residency_removes: Default::default(),
            deferred_residency_removes: Default::default(),
            present_frames: Default::default(),
        };
        // Dedicated/traced: open archive at device init so shard load is off the first-create path.
        if crate::archive::load_at_start() {
            let _ = metal.archive();
        }
        Ok(metal)
    }

    /// Queue a removal-only residency `commit`; `commits` is the heap's set-commit counter.
    pub(crate) fn defer_residency_remove(
        &self,
        set: &ProtocolObject<dyn MTLResidencySet>,
        removes: u64,
        commits: &std::cell::Cell<u64>,
    ) {
        if removes == 0 {
            return;
        }
        let id = set as *const ProtocolObject<dyn MTLResidencySet> as usize;
        let mut pending = self.pending_residency_removes.borrow_mut();
        pending
            .entry(id)
            .and_modify(|(_, n, _)| *n += removes)
            .or_insert_with(|| (set.retain(), removes, commits as *const _));
        self.deferred_residency_removes
            .set(self.deferred_residency_removes.get() + removes);
    }

    pub(crate) fn clear_deferred_residency(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        let id = set as *const ProtocolObject<dyn MTLResidencySet> as usize;
        if let Some((_, n, _)) = self.pending_residency_removes.borrow_mut().remove(&id) {
            self.deferred_residency_removes
                .set(self.deferred_residency_removes.get().saturating_sub(n));
        }
    }

    /// Commit deferred removals at present (≥64 removes, or every 32 frames). `force` for tests.
    pub fn flush_deferred_residency(&self, force: bool) {
        let n = self.deferred_residency_removes.get();
        let frame = self.present_frames.get();
        if !force && n < 64 && !(n > 0 && frame.is_multiple_of(32)) {
            return;
        }
        if n == 0 && self.pending_residency_removes.borrow().is_empty() {
            return;
        }
        for (_, (set, _, commits)) in self.pending_residency_removes.borrow_mut().drain() {
            residency_timed("heap_commit_deferred", Some(&set), || set.commit());
            // SAFETY: `commits` is Heap::set_commits; Metal residency is single-threaded here.
            unsafe {
                (*commits).set((*commits).get() + 1);
            }
        }
        self.deferred_residency_removes.set(0);
    }

    /// Tests: force the ICB compute path on or off regardless of the env switch.
    pub fn with_indirect_commands(mut self, on: bool) -> Self {
        self.indirect_commands = on;
        self
    }

    /// `(runs formed with L≥2, commands coalesced into those runs)` since this backend was made.
    pub fn icb_stats(&self) -> (u64, u64) {
        (self.icb_runs.get(), self.icb_cmds.get())
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.dev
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

    /// At most `n` passes of a submission in one command buffer (0: no limit).
    pub fn with_encode_parallel(mut self, on: bool) -> Self {
        self.encode_parallel = on;
        self
    }

    pub fn with_passes_per_buffer(mut self, n: usize) -> Metal {
        self.passes_per_buffer = n;
        self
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

    /// Heaps' sets ask to stay resident (`VICTORY_METAL_REQUEST_RESIDENCY`).
    pub fn with_requested_residency(mut self, on: bool) -> Metal {
        self.request_residency = on;
        self
    }

    /// The heaps' sets alone, whatever the Mac's memory: what [`Metal::new`] chooses on a large one.
    pub fn with_heap_sets(mut self) -> Metal {
        self.residency_sets = sets_supported(&self.dev);
        self.pool_sets = false;
        self
    }

    /// Gate consecutive `ExecuteIndirect` records in one dispatch (`true`) or one per record
    /// (`false`); overrides `VICTORY_GATE_BATCH`.
    pub fn with_gate_batch(mut self, on: bool) -> Metal {
        self.gate_batch = on;
        self
    }

    /// Metal's own estimate of how much GPU memory this device can keep
    /// resident at once, in bytes (`recommendedMaxWorkingSetSize`).
    pub fn recommended_working_set(&self) -> u64 {
        self.dev.recommendedMaxWorkingSetSize()
    }
}

/// Load an owned copy of the metallib bytes directly into Metal.
pub(crate) fn load_library(dev: &Dev, lib: &[u8]) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    let data = dispatch2::DispatchData::from_bytes(lib);
    dev.newLibraryWithData_error(&data)
        .map_err(|e| e.localizedDescription().to_string())
}

type Job = Box<dyn FnOnce() + Send>;

/// Times a non-zero `within` wait returned a pipeline on the calling (frame) thread.
static INLINE_COMPILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Process-wide in-frame compile waits (also on the frame line as `inline_compiles` when traced).
pub fn inline_compiles() -> u64 {
    INLINE_COMPILES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pipelines waiting for a `pipeline-compile` thread. The one asked for last goes first: it is
/// the one a frame may be waiting for, behind those earlier frames put off.
static JOBS: (std::sync::Mutex<Vec<Job>>, std::sync::Condvar) = (std::sync::Mutex::new(Vec::new()), std::sync::Condvar::new());

/// Workers for pipeline compiles: the performance cores but two (BareMetal #655 / #605), matching
/// the shader prewarm pool so Metal's compiler service does not take every core at default QoS.
fn compile_pool_size(cores: usize) -> usize {
    let performance = {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *mut std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        let mut n: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: documented sysctl name and an int-sized output.
        let ok = unsafe {
            sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr(), (&raw mut n).cast(), &mut len, std::ptr::null_mut(), 0)
        } == 0;
        (ok && n > 0).then_some(n as usize)
    };
    compile_pool_for(cores, performance)
}

fn compile_pool_for(cores: usize, performance: Option<usize>) -> usize {
    let fast = performance.unwrap_or(cores).min(cores);
    fast.saturating_sub(2).max(2).min(cores).max(1)
}

fn lower_compile_priority() {
    // Always DEFAULT/−15 (flag off and =map): same as shader-prewarm / perf/next off path.
    victory_platform::thread::apply_compile_pool_qos();
}

/// Runs `job` on a `pipeline-compile` thread (performance cores but two, low priority).
fn compile_later(job: Job) {
    static THREADS: std::sync::Once = std::sync::Once::new();
    THREADS.call_once(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let n = compile_pool_size(cores);
        tracing::info!(threads = n, cores, "pipeline compile pool started");
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("pipeline-compile-{i}")).spawn(|| {
                lower_compile_priority();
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

/// What the job `start` gives makes, on a `pipeline-compile` thread, if it comes within `wait`.
/// `None` while it is still being made: the same `key` later picks it up, without waiting again
/// (its draws come many times a frame, and frames after the first would stall on it in turn).
///
/// A non-zero `wait` that returns a result is an in-frame compile hitch: counted on the frame
/// line as `inline_compiles` / `inline_compile_wait` when `VICTORY_TRACE_FRAME_TIME=1`. The native
/// frame path passes [`std::time::Duration::ZERO`] unless `VICTORY_INLINE_COMPILES=1`.
pub(crate) fn within<T: 'static, J: FnOnce() -> T + Send + 'static>(
    compiling: &Compiling<T>,
    key: [u8; 32],
    wait: std::time::Duration,
    start: impl FnOnce() -> Result<J, String>,
) -> Result<Option<T>, String> {
    use std::sync::mpsc::RecvTimeoutError;
    let started = compiling.borrow_mut().remove(&key);
    let (rx, wait) = match started {
        Some(rx) => (rx, std::time::Duration::ZERO),
        None => {
            let job = start()?;
            let (tx, rx) = std::sync::mpsc::channel();
            compile_later(Box::new(move || {
                let _ = tx.send(crate::archive::Sendable(job()));
            }));
            (rx, wait)
        }
    };
    if wait.is_zero() {
        match rx.try_recv() {
            Ok(made) => Ok(Some(made.0)),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                compiling.borrow_mut().insert(key, rx);
                Ok(None)
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err("the pipeline's compile thread ended without a result".into())
            }
        }
    } else {
        let began = std::time::Instant::now();
        match rx.recv_timeout(wait) {
            Ok(made) => {
                let ns = began.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                crate::frame_time::count(crate::frame_time::Metric::InlineCompiles, 1);
                crate::frame_time::count(crate::frame_time::Metric::InlineCompileWait, ns);
                let n = INLINE_COMPILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        inline_compiles = n,
                        ms = began.elapsed().as_millis() as u64,
                        "waited for a pipeline compile on the frame"
                    );
                }
                Ok(Some(made.0))
            }
            Err(RecvTimeoutError::Timeout) => {
                compiling.borrow_mut().insert(key, rx);
                Ok(None)
            }
            Err(RecvTimeoutError::Disconnected) => {
                Err("the pipeline's compile thread ended without a result".into())
            }
        }
    }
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

impl Compiler {
    /// DXIL to a compute pipeline state: converted, loaded, then from the archive or compiled.
    fn compute(&self, dxil: &[u8], layout: Option<&RootLayout>) -> Result<ComputeState, String> {
        // A pipeline that crashed Metal's compiler on an earlier run would only crash it again.
        let crash_key = crate::disk::key(&[dxil]);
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
        // Needed when `VICTORY_INDIRECT_COMMANDS=1` executes through an ICB; harmless otherwise.
        d.setSupportIndirectCommandBuffers(true);
        match &self.archive {
            Some(a) => a.compute(&self.dev, &d, &crash_key),
            None => crate::archive::compile_compute(&self.dev, &d, &crash_key),
        }
    }
}

impl ComputeBackend for Metal {
    type Queue = Queue;
    type Fence = Fence;
    type Buffer = Buffer;
    type Pipeline = Pipeline;
    type Heap = crate::gfx::Heap;

    fn create_queue(&self) -> Result<Queue, String> {
        let q = self.dev.newCommandQueue().ok_or("newCommandQueue failed")?;
        let order = crate::gfx::track_event(self.dev.newSharedEvent().ok_or("newSharedEvent failed")?);
        // With the heaps' sets alone the host orders the queue's work from the start; with the
        // pool's set too, from when that set joins the queue (`make_resident`).
        let ordered = self.residency_sets && !self.pool_sets;
        Ok(Queue(q, std::cell::Cell::new(ordered), order, std::cell::Cell::new(0)))
    }

    fn create_fence(&self, initial: u64) -> Result<Fence, String> {
        let e = crate::gfx::track_event(self.dev.newSharedEvent().ok_or("newSharedEvent failed")?);
        Ok(Fence::new(e, initial))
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
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the range (alignment or size)")?;
        victory_platform::host_writes::note_host_write(
            victory_platform::host_writes::HostWriter::NocopyCreate,
            ptr as usize,
            len,
        );
        Ok(Buffer {
            buf,
            base: ptr,
            pool: true,
            gpu: Default::default(),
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
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        // SAFETY: the caller keeps `ptr..ptr+len` mapped until `released` becomes true.
        let buf = unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    p,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    Some(&dealloc),
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the range (alignment or size)")?;
        Ok(Buffer {
            buf,
            base: ptr,
            // Short-lived host buffers stay encoder-named instead of joining the queue pool set.
            pool: false,
            gpu: Default::default(),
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
                MTLResourceOptions::StorageModeShared,
                Some(&free),
            )
        };
        let Some(buf) = buf else {
            // SAFETY: no buffer was made over the range.
            unsafe { crate::mem::Stitch::free(ptr, len) };
            return Err("newBufferWithBytesNoCopy refused a stitched range".into());
        };
        victory_platform::host_writes::note_host_write(
            victory_platform::host_writes::HostWriter::NocopyCreate,
            ptr as usize,
            len,
        );
        // Under POOL_RELEASE_HOLD, stitched spans stay encoder-named (baremetal `8a5745869`).
        let pool = !pool_release_hold();
        Ok((
            Buffer {
                buf,
                base: ptr,
                pool,
                gpu: Default::default(),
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
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or("newBufferWithBytesNoCopy refused the alias range (alignment or size)")?;
        Ok(Buffer {
            buf,
            base: ptr,
            pool: false,
            gpu: Default::default(),
            resident: Default::default(),
            views: Default::default(),
        })
    }

    fn reclaim_completed(&self) {
        self.let_go_of_done();
    }

    fn host_buffer(&self, len: usize) -> Result<(Buffer, *mut u8), String> {
        let buf = self
            .dev
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or("no host buffer")?;
        let base = buf.contents().as_ptr().cast::<u8>();
        let buffer = Buffer {
            buf,
            base,
            pool: false,
            gpu: Default::default(),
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
        let mut joined = false;
        for b in buffers.iter().filter(|b| b.pool && !b.is_resident()) {
            set.addAllocation(ProtocolObject::from_ref(&*b.buf));
            *b.resident.borrow_mut() = Some(set.clone());
            self.count(|c| c.added += 1);
            joined = true;
        }
        if joined {
            set.commit();
        }
        if !queue.1.replace(true) {
            queue.0.addResidencySet(&set);
            self.count(|c| c.queues += 1);
        }
        Ok(())
    }

    fn gpu_address(&self, b: &Buffer, title: *const u8) -> u64 {
        let mut gpu = b.gpu.get();
        if gpu == 0 {
            gpu = b.buf.gpuAddress();
            b.gpu.set(gpu);
        }
        gpu + (title as usize - b.base as usize) as u64
    }

    fn name_pipeline(&self, p: &Pipeline, name: &str) {
        if self.trace_fails || self.gate_stats.is_some() || crate::gpu_passes::enabled() {
            let key = Retained::as_ptr(&p.0) as *const u8 as usize;
            self.pipe_names.borrow_mut().insert(key, name.to_string());
        }
    }

    fn create_compute_pipeline(&self, dxil: &[u8]) -> Result<Pipeline, String> {
        Ok(Pipeline(self.compiler()?.compute(dxil, None)?, self.static_samplers(None)?))
    }

    fn create_compute_pipeline_with(
        &self,
        dxil: &[u8],
        layout: &RootLayout,
    ) -> Result<Pipeline, String> {
        Ok(Pipeline(self.compiler()?.compute(dxil, Some(layout))?, self.static_samplers(Some(layout))?))
    }

    /// Converted and compiled on a `pipeline-compile` thread, so pipelines put off past `wait`
    /// are made side by side while the frame goes on.
    fn create_compute_pipeline_within(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        wait: std::time::Duration,
    ) -> Result<Option<Pipeline>, String> {
        let _hold = crate::pipeline_hold::Guard::enter(crate::pipeline_hold::Kind::Compute);
        let made = within(&self.compiling, compile_key(dxil, layout), wait, || {
            let (compiler, dxil, layout) = (self.compiler()?, dxil.to_vec(), layout.cloned());
            Ok(move || compiler.compute(&dxil, layout.as_ref()))
        })?;
        made.map(|state| Ok(Pipeline(state?, self.static_samplers(layout)?))).transpose()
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

    fn signal(&self, fence: &Fence, value: u64) {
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
            while !s.epochs.is_empty() {
                s.retire_active_waiters();
                s.epochs.pop_back();
            }
            if let Some(ev) = self.dev.newSharedEvent() {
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

    fn completed(&self, fence: &Fence) -> u64 {
        fence
            .1
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gc_and_completed()
    }

    fn wait(&self, fence: &Fence, value: u64, timeout_ms: u64) -> bool {
        let Some((event, raw)) = fence.encode_wait(value) else {
            return true;
        };
        event.waitUntilSignaledValue_timeoutMS(raw, timeout_ms)
    }
}

#[cfg(test)]
mod tests {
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
            && std::env::var_os("VICTORY_MSC_DYLIB").is_none()
        {
            eprintln!("skipped: Metal Shader Converter not installed");
            return None;
        }
        Some(Metal::new().unwrap())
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
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
        }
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

    /// The heaps' sets are the default only from 32 GiB (the world's set holds 17 to 18 GB), `heap`
    /// forces them on any Mac, `0` names everything per encoder and `1` adds the pool's queue set.
    #[test]
    fn the_default_residency_mode_follows_the_macs_memory() {
        const GIB: u64 = 1 << 30;
        assert_eq!(residency_mode(None, true, 18 * GIB), (false, false));
        assert_eq!(residency_mode(None, true, 32 * GIB), (true, false));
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

    #[test]
    fn compile_pool_is_the_performance_cores_but_two() {
        assert_eq!(compile_pool_for(10, None), 8);
        assert_eq!(compile_pool_for(10, Some(8)), 6);
        assert_eq!(compile_pool_for(2, None), 2);
        assert_eq!(compile_pool_for(1, None), 1);
    }

    /// A pipeline still compiling when the wait ends is not an error: the same call later picks
    /// it up, and nothing is compiled twice.
    #[test]
    fn a_pipeline_still_compiling_is_picked_up_later() {
        let Some(m) = backend() else { return };
        let none = std::time::Duration::ZERO;
        let (tx, rx) = std::sync::mpsc::channel();
        m.compiling.borrow_mut().insert(compile_key(AFFINE, None), rx);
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
}
