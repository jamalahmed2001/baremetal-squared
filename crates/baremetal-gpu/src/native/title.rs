//! What the title-facing objects (`queue.rs`, `fence.rs`, `list.rs`) need from the native host,
//! generic over the backend: queues and fences by the title's object address, title lists cut at
//! memory-value waits, and `hold.rs`'s per-queue FIFO of held work in front of
//! [`NativeHost::execute`]. The macOS glue (`glue.rs`) instantiates it once with Metal.
//!
//! Ordering. Work on one title queue is one backend queue, so submissions run in the order they
//! were made. A list segment that waits for a memory value another queue's list writes stays on
//! the CPU side until the value is there (`hold.rs`; the GPU's own writes into title memory are
//! visible to the CPU as they land, there is no copy); everything else goes to the GPU at once and
//! is never waited for. Fence signals that need no CPU decision are encoded on the GPU
//! (`MTLSharedEvent`); behind held work they are held too, so that they stay in order. Fence
//! waits stay on the CPU by default. When the backend reports error-safe event signaling
//! (`ComputeBackend::supports_error_safe_event_wait`), committed intra-frame fence waits and
//! uniquely matched bottom-of-pipe value waits whose producer queue backlog is bounded
//! (`queue_in_flight <= 2`) may lower to GPU `encodeWaitForEvent` while all other waits remain
//! CPU-held with prep-ahead.

use super::host::NativeHost;
use super::list::{Binding, ComputePso, NativeList};
use super::memory::PoolTable;
use crate::hold::{CoalescedWorld, Held, HoldKind, Item, ValueWait};
use baremetal_core::fast_hash::{HashMap, HashSet};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use baremetal_backend::resources::{Format, GraphicsBackend, PresentBackend};
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{Metric, Timer};

/// A wait for a memory value (`Wait32BitValueX`, `Wait64BitValueX`): the value at `address`
/// (`bytes` 4 or 8, masked) compared with `reference` by a D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub address: u64,
    pub bytes: u8,
    pub comparison: u32,
    pub reference: u64,
    pub mask: u64,
}

impl From<Wait> for ValueWait {
    fn from(w: Wait) -> ValueWait {
        ValueWait {
            address: w.address,
            bytes: w.bytes,
            comparison: w.comparison,
            reference: w.reference,
            mask: w.mask,
        }
    }
}

/// A title list: the recording [`NativeList`] plus the segments cut off it at waits recorded after
/// commands, each with the waits at its start.
pub struct TitleList<B: GraphicsBackend> {
    pub(super) done: Vec<(NativeList<B>, Vec<Wait>)>,
    /// The list the calls record into, and the waits at its start.
    pub list: NativeList<B>,
    waits: Vec<Wait>,
    /// Waits recorded: the ones that cut a segment.
    pub cuts: u32,
    /// The title pipeline object `SetPipelineState` named last (0: none), and the primitive
    /// topology set (the console's `D3D_PRIMITIVE_TOPOLOGY`).
    pub pipeline: usize,
    pub topology: u32,
    /// The formats of the targets `OMSetRenderTargets` bound last.
    pub targets: TargetFormats,
    /// Whether every target `OMSetRenderTargets` bound last has a host texture. When one has
    /// none the binding is refused (a partial one would renumber the slots) and draws are
    /// dropped until the title binds a set the host can make.
    pub targets_ready: bool,
    /// The strides of the bound vertex buffers by slot, which a guessed pipeline is made from at
    /// its draw, and the title resources bound as targets (for the target trace).
    pub strides: Vec<u32>,
    pub target_keys: Vec<usize>,
    /// List-local root tables, heaps, and cached draw/dispatch commands recorded without `TITLE`.
    #[cfg(target_os = "macos")]
    pub(crate) fast: super::list_local::FastState<B>,
    /// Monotonic reset counter so off-lock `packet_prep::bake` snapshots detect list resets.
    #[cfg(target_os = "macos")]
    pub(super) packet_epoch: u64,
}

/// The formats of a draw's bound colour and depth targets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TargetFormats {
    pub color: Vec<Format>,
    pub depth: Option<Format>,
}

impl<B: GraphicsBackend> Default for TitleList<B> {
    fn default() -> Self {
        TitleList {
            done: Vec::new(),
            list: NativeList::default(),
            waits: Vec::new(),
            cuts: 0,
            pipeline: 0,
            topology: 0,
            targets: TargetFormats::default(),
            targets_ready: true,
            strides: Vec::new(),
            target_keys: Vec::new(),
            #[cfg(target_os = "macos")]
            fast: super::list_local::FastState::default(),
            #[cfg(target_os = "macos")]
            packet_epoch: 0,
        }
    }
}

impl<B: GraphicsBackend> TitleList<B> {
    /// `Reset`.
    pub fn reset(&mut self) {
        #[cfg(target_os = "macos")]
        super::metalfx::forget(std::ptr::from_ref(self) as usize);
        #[cfg(target_os = "macos")]
        let next_epoch = self.packet_epoch.wrapping_add(1);
        *self = TitleList::default();
        #[cfg(target_os = "macos")]
        {
            self.packet_epoch = next_epoch;
        }
    }

    /// A wait recorded at the current position: at the start of the segment if it has no commands
    /// yet, else the segment ends here and the wait starts the next one (state carries over).
    pub fn wait(&mut self, w: Wait) {
        #[cfg(target_os = "macos")]
        let has_fast = self.fast.segment_has_cmds(self.done.len());
        #[cfg(not(target_os = "macos"))]
        let has_fast = false;
        if !self.list.is_empty() || has_fast {
            let segment = self.list.cut();
            self.done
                .push((segment, std::mem::replace(&mut self.waits, vec![w])));
            self.cuts += 1;
        } else {
            self.waits.push(w);
        }
    }

    /// Record an `XboxBvhBuilder` HW-RT batch at the current position of this command list:
    /// cuts a segment so all preceding dispatches (e.g., skinning / instance-transform shaders)
    /// complete on the GPU before the Metal BLAS/TLAS build runs, and all following dispatches
    /// (RT shadows / RTGI) see the freshly built structures.
    pub fn hw_rt_batch(&mut self, batch_id: u64) {
        #[cfg(target_os = "macos")]
        let has_fast = self.fast.segment_has_cmds(self.done.len());
        #[cfg(not(target_os = "macos"))]
        let has_fast = false;
        if !self.list.is_empty() || has_fast {
            let segment = self.list.cut();
            self.done.push((segment, std::mem::take(&mut self.waits)));
            self.cuts += 1;
        }
        self.list.hw_rt_before.push(batch_id);
    }

    #[cfg(target_os = "macos")]
    pub(super) fn waits_slice(&self) -> &[Wait] {
        &self.waits
    }

    /// The segments a submission runs, in order (copies: the title may reset and re-record).
    /// The copies clone `Rc`s that the title's recording threads clone and drop under the title's
    /// lock, and `Rc` counts are not atomic: `_locked` is there so that only a holder of the title
    /// (inside `glue::with_title`) can take them.
    pub fn segments<P: PresentBackend + super::host::DescriptorBackend>(&self, _locked: &Title<P>) -> Vec<(NativeList<B>, Vec<Wait>)> {
        self.done
            .iter()
            .map(|(l, w)| (l.snapshot(), w.clone()))
            .chain([(self.list.snapshot(), self.waits.clone())])
            .collect()
    }
}

/// Counters for the frame line and the tests.
#[derive(Default, Debug, Clone)]
pub struct Stats {
    /// Segments queued by `ExecuteCommandLists`.
    pub segments: u64,
    /// Groups of segments handed to the GPU (a piece is what `hold` runs together).
    pub pieces: u64,
    /// Pieces the host refused (an address outside the mapped pools, ...): logged, their fences
    /// are signalled all the same.
    pub refused: u64,
    /// Segments that waited for a memory value before they ran.
    pub waited: u64,
    /// Held waits broken after `BAREMETAL_HOLD_LIMIT` ([`Title::hold_limit`]).
    pub broken: u64,
    /// Title textures detiled (again) because their memory changed.
    pub detiles: u64,
    /// Textures whose layout the host cannot detile (counted once per content).
    pub undetilable: u64,
    /// GPU-written textures copied back into title memory, and their bytes.
    pub copied_back: u64,
    pub copied_back_bytes: u64,
    /// Of those bytes, the ones in memory the title asked to be CPU-cached (`cpu_kind`).
    pub copied_back_cached_bytes: u64,
    /// Written textures read back and compared, copied or not: most find nothing new.
    pub copy_back_checks: u64,
    /// The time copying back took, all of it under the title lock.
    pub copy_back_time: std::time::Duration,
}

/// Why a mesh dispatch could not be recorded. Retained in the pipeline cache so every
/// attempted dispatch is counted, while shader diagnostics are emitted only once.
#[derive(Clone, Copy, Debug)]
pub enum MeshRefusal { OverLimit, ConversionFailed, NoPipeline }

/// What a title pipeline object became on the host.
pub enum Pipe<B: GraphicsBackend> {
    Compute(Rc<ComputePso<B>>),
    /// With the argument layout of its translated shaders (none: the title's root as it is).
    /// A mesh pipeline is one too (its backend pipeline has a mesh thread-group size).
    Render(Rc<B::RenderPipeline>, Option<Rc<Binding>>),
    MeshRefused(MeshRefusal),
    /// A guessed graphics pipeline (`BAREMETAL_GUESS_GRAPHICS`): made, per target formats and
    /// vertex strides, at its draws.
    Guess(Rc<Guessed<B>>),
    /// A guessed graphics slot without a vertex producer.
    #[cfg(target_os = "macos")]
    Skipped,
    /// No pipeline, for the reason given (a [`why`] constant); work using it is dropped. The
    /// details (which shader, what the translator said) are logged once where it was refused.
    Refused(&'static str),
}

/// Why a title pipeline has no host pipeline: the reasons of [`Pipe::Refused`], each logged once
/// as the reason its work is dropped. A reason starting "put off" is not a refusal: a later draw
/// makes the pipeline.
pub mod why {
    pub const PUT_OFF_TRANSLATION: &str = "put off until its shaders are translated (the frame's pipeline budget is spent)";
    pub const PUT_OFF_COMPILE: &str = "put off until Metal has compiled its pipeline";
    pub const NO_SHADERS: &str = "the title pipeline has no shaders the host registered";
    pub const TRANSLATION: &str = "the translator refused a shader (logged as \"translation: ...\")";
    pub const UNSUPPORTED: &str = "a translated shader needs what the host does not support (logged with the pipeline)";
    pub const CONVERSION: &str = "Metal Shader Converter or Metal refused the pipeline (logged as \"conversion: ...\")";
    pub const STATE: &str = "a pipeline state or vertex layout the host cannot make (logged with the pipeline)";
    pub const NO_THREADS: &str = "a compute shader without a thread group size";
    pub const NO_COMPUTE: &str = "a compute pipeline without a compute shader";
    pub const NO_VERTEX: &str = "a graphics pipeline without a vertex shader";
    pub const BUILDER_HELD: &str = "a BVH builder pipeline was not made, so every dispatch of the builder is dropped";

    /// Whether `why` is a put-off pipeline (made later), not a refused one.
    pub fn is_put_off(why: &str) -> bool {
        why.starts_with("put off")
    }
}

impl<B: GraphicsBackend> Clone for Pipe<B> {
    fn clone(&self) -> Self {
        match self {
            Pipe::Compute(p) => Pipe::Compute(p.clone()),
            Pipe::Render(p, b) => Pipe::Render(p.clone(), b.clone()),
            Pipe::MeshRefused(r) => Pipe::MeshRefused(*r),
            Pipe::Guess(g) => Pipe::Guess(g.clone()),
            #[cfg(target_os = "macos")]
            Pipe::Skipped => Pipe::Skipped,
            Pipe::Refused(w) => Pipe::Refused(w),
        }
    }
}

pub type GuessKey = (Vec<u32>, bool);

/// The shaders of a guessed pipeline and the host pipelines made from them so far.
pub struct Guessed<B: GraphicsBackend> {
    pub vs: Arc<baremetal_shader::emit::HostShader>,
    pub ps: Option<Arc<baremetal_shader::emit::HostShader>>,
    pub name: String,
    /// The pipeline's state with the targets of its draw ([`Graphics::for_draw`] completes it).
    pub state: super::state::Graphics,
    /// The vertex shader's container, translated again for rectangle lists at the first such draw.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) vs_source: Arc<crate::pipeline::Shader>,
    /// By the strides and rectangle-strip flag they were made for.
    pub made: std::cell::RefCell<HashMap<GuessKey, Pipe<B>>>,
}

/// An operation that must keep its place between list submissions in the held FIFO.
enum QueuedAction<B: PresentBackend + super::host::DescriptorBackend> {
    Signal(usize, Rc<B::Queue>, Rc<B::Fence>, u64),
    /// A Signal whose title queue or fence the backend could not make yet: title queue, title
    /// fence (or a ghost key: [`GHOST`]), the fence's initial value, the value. Held until
    /// [`Title::make_unmade`] makes both, it holds its queue as a refused Signal does, and is never
    /// dropped: every waiter on the value would wait forever (#486, #532).
    Unmade(usize, usize, u64, u64),
    Present(usize, Rc<B::Queue>, Rc<B::Surface>, Vec<Rc<B::Texture>>),
}

/// Conservative total-queue backlog cap when a backend only exposes `queue_in_flight`.
const MAX_GPU_WAIT_IN_FLIGHT: u64 = 2;
/// Exact per-signal backlog cap when a backend exposes monotonic `(committed, completed)` sequence
/// progress (`ahead = sig_cseq.saturating_sub(completed) <= MAX_GPU_WAIT_AHEAD`), keeping
/// worst-case GPU wait well below Metal's 5 s timeout without blocking on later producer CBs.
const MAX_GPU_WAIT_AHEAD: u64 = 8;
/// Global across-all-queues CB cap below Apple AGX's ~64-CB scheduling saturation cliff.
const MAX_GLOBAL_GPU_WAIT_FLIGHTS: u64 = 48;

/// Returns whether a producer signal committed at `commit_seq` is within the safe GPU-wait budget.
#[inline]
fn producer_within_wait_budget<B: baremetal_backend::backend::ComputeBackend>(
    backend: &B,
    queue: &B::Queue,
    commit_seq: Option<u64>,
) -> bool {
    if backend.global_in_flight() >= MAX_GLOBAL_GPU_WAIT_FLIGHTS {
        return false;
    }
    if let Some(sig_cseq) = commit_seq
        && let Some((_, completed)) = backend.queue_commit_progress(queue)
    {
        return sig_cseq.saturating_sub(completed) <= MAX_GPU_WAIT_AHEAD;
    }
    backend.queue_in_flight(queue) <= MAX_GPU_WAIT_IN_FLIGHT
}

/// A queue `Signal` already committed to the backend, eligible for bounded GPU wait lowering
/// while its producer backlog stays within [`producer_within_wait_budget`].
struct CommittedSignal<B: PresentBackend + super::host::DescriptorBackend> {
    fence: std::rc::Weak<B::Fence>,
    producer_queue: Rc<B::Queue>,
    producer_commit_seq: Option<u64>,
    value: u64,
}

/// A trailing `Write32/64BitValueBottomOfPipeX` already committed to the backend with a
/// host-internal event signal, eligible for bounded GPU wait lowering when uniquely matched
/// and free of ambiguous GPU/CPU writes.
struct CommittedValueWrite<B: PresentBackend + super::host::DescriptorBackend> {
    address: u64,
    bytes: u8,
    value: u64,
    observed_at_commit: Option<u64>,
    producer_queue_id: usize,
    producer_queue: Rc<B::Queue>,
    producer_commit_seq: Option<u64>,
    fence: Rc<B::Fence>,
    fence_value: u64,
    ambiguous: bool,
    /// True when multiple strictly-monotonic writes to `(address, bytes)` are in flight on the
    /// same FIFO producer queue (eligible for full-width `GREATER_EQUAL` lowering only).
    monotonic_chain: bool,
}

/// Per-queue mirror of items currently in [`Title::held`] so [`Title::pump`] can tell whether a
/// `FenceWait` is strictly at its queue's head with consumer work behind it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueItem {
    Segment(usize),
    Action(usize),
    FenceWait(usize),
}

/// State used to track committed producers and lower bounded, error-safe intra-frame waits to
/// GPU `encodeWaitForEvent`.
struct GpuWaitLowering<B: PresentBackend + super::host::DescriptorBackend> {
    /// Committed queue `Signal`s keyed by `Rc::as_ptr(&fence) as usize`.
    committed_signals: HashMap<usize, CommittedSignal<B>>,
    /// In-flight committed trailing `Write32/64BitValueBottomOfPipeX` entries.
    committed_value_writes: Vec<CommittedValueWrite<B>>,
    /// Host-only fence + monotonic sequence per producer queue for committed bottom-of-pipe value
    /// writes (one per queue so a fast queue signaling `seq+1` can never prematurely satisfy a wait
    /// on a slower queue's `seq` or evict its in-flight write; never added to `Title::fences`, so
    /// never surfaced via `completed()`).
    value_fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    /// Per-queue FIFO mirror of `Title::held`.
    queue_items: HashMap<usize, VecDeque<QueueItem>>,
    /// Per-wait-token `(consumer_queue, target_value)`.
    wait_meta: HashMap<usize, (usize, u64)>,
    /// Per-segment `ValueWait`s keyed by `Rc::as_ptr(&seg) as usize` (only for waiting segments).
    segment_waits: HashMap<usize, Vec<ValueWait>>,
    /// Lowered GPU waits queued for the next execution on each consumer queue.
    pending_gpu_waits: HashMap<usize, Vec<(Rc<B::Fence>, u64)>>,
    /// Byte ranges written by `Cmd::Fill`/`Cmd::Copy` in currently held segments, keyed by segment ptr.
    held_write_ranges: HashMap<usize, Vec<(u64, u64)>>,
    /// Explicit `NativeList::value_writes` carried by currently held segments, keyed by segment ptr.
    held_value_writes: HashMap<usize, Vec<(u64, u8, u64)>>,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Default for GpuWaitLowering<B> {
    fn default() -> Self {
        Self {
            committed_signals: Default::default(),
            committed_value_writes: Vec::new(),
            value_fences: Default::default(),
            queue_items: Default::default(),
            wait_meta: Default::default(),
            segment_waits: Default::default(),
            pending_gpu_waits: Default::default(),
            held_write_ranges: Default::default(),
            held_value_writes: Default::default(),
        }
    }
}

#[inline]
fn is_full_ge_wait(w: &ValueWait) -> bool {
    const GREATER_EQUAL: u32 = 7;
    let full_mask = if w.bytes == 4 { u64::from(u32::MAX) } else { u64::MAX };
    w.comparison == GREATER_EQUAL && w.mask == full_mask
}

#[inline]
fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Collects `(dst, len)` byte ranges of every `Cmd::Fill` and `Cmd::Copy` in `list`.
fn list_write_ranges<B: GraphicsBackend>(list: &NativeList<B>) -> Vec<(u64, u64)> {
    use super::list::Cmd;
    let mut out = Vec::new();
    for cmd in &list.cmds {
        match *cmd {
            Cmd::Fill { dst, len, .. } | Cmd::Copy { dst, len, .. } if len > 0 => {
                out.push((dst, len as u64));
            }
            _ => {}
        }
    }
    for &(dst, bytes, _) in &list.value_writes {
        if bytes > 0 {
            out.push((dst, u64::from(bytes)));
        }
    }
    out
}

/// Extracts `Write32BitValueBottomOfPipeX` / `Write64BitValueBottomOfPipeX` writes from `refs`,
/// returning `(address, bytes, value, ambiguous)` tuples. Prefers the explicit `value_writes`
/// recorded by `NativeList::write_value` (preserving adjacent 8-byte semaphore slots and mid-list
/// bottom-of-pipe writes), and falls back to scanning trailing 1-byte `Cmd::Fill`s when none were
/// recorded explicitly. Any write overlapped by another `value_write` or by a `Cmd::Copy` /
/// non-value `Cmd::Fill` in `refs` is marked `ambiguous = true`.
fn extract_trailing_value_writes<B: GraphicsBackend>(
    refs: &[&NativeList<B>],
) -> Vec<(u64, u8, u64, bool)> {
    use super::list::Cmd;
    let mut explicit: Vec<(u64, u8, u64, bool)> = Vec::new();
    for list in refs {
        for &(address, bytes, value) in &list.value_writes {
            let mut ambiguous = false;
            for prev in &mut explicit {
                if ranges_overlap(prev.0, u64::from(prev.1), address, u64::from(bytes)) {
                    prev.3 = true;
                    ambiguous = true;
                }
            }
            explicit.push((address, bytes, value, ambiguous));
        }
    }
    if !explicit.is_empty() {
        // Explicit `value_writes` stay out of `list.cmds` until submission time, so any
        // overlapping `Cmd::Copy` or `Cmd::Fill` in `refs` conservatively marks it ambiguous.
        for entry in &mut explicit {
            if entry.3 {
                continue;
            }
            let (base, len) = (entry.0, u64::from(entry.1));
            for list in refs {
                for cmd in &list.cmds {
                    match *cmd {
                        Cmd::Copy { dst, len: clen, .. }
                            if clen > 0 && ranges_overlap(dst, clen as u64, base, len) =>
                        {
                            entry.3 = true;
                            break;
                        }
                        Cmd::Fill { dst, len: flen, .. }
                            if flen > 0 && ranges_overlap(dst, flen as u64, base, len) =>
                        {
                            entry.3 = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if entry.3 {
                    break;
                }
            }
        }
        return explicit;
    }

    let mut tail_rev: Vec<(u64, u8)> = Vec::new();
    'outer: for list in refs.iter().rev() {
        for cmd in list.cmds.iter().rev() {
            match *cmd {
                Cmd::Fill { dst, len: 1, value } => tail_rev.push((dst, value)),
                ref c if c.is_barrier() => continue,
                _ => break 'outer,
            }
        }
    }
    if tail_rev.len() < 4 {
        return Vec::new();
    }
    tail_rev.reverse();

    let mut runs: Vec<(u64, u8, u64, bool)> = Vec::new();
    let mut i = 0;
    while i < tail_rev.len() {
        let base = tail_rev[i].0;
        let mut len = 1usize;
        while i + len < tail_rev.len()
            && len < 8
            && tail_rev[i + len].0 == base.saturating_add(len as u64)
        {
            len += 1;
        }
        if i + len < tail_rev.len() && tail_rev[i + len].0 == base.saturating_add(len as u64) {
            let mut total = len;
            while i + total < tail_rev.len()
                && tail_rev[i + total].0 == base.saturating_add(total as u64)
            {
                total += 1;
            }
            i += total;
            continue;
        }
        if len == 4 || len == 8 {
            let mut bytes = [0u8; 8];
            for k in 0..len {
                bytes[k] = tail_rev[i + k].1;
            }
            let val = u64::from_le_bytes(bytes);
            let mut ambiguous = false;
            for prev in &mut runs {
                if ranges_overlap(prev.0, u64::from(prev.1), base, len as u64) {
                    prev.3 = true;
                    ambiguous = true;
                }
            }
            runs.push((base, len as u8, val, ambiguous));
        }
        i += len;
    }
    runs
}

/// Drops already-satisfied GPU waits and merges duplicate fence entries (keeping the max value).
fn normalize_gpu_waits<B: PresentBackend + super::host::DescriptorBackend>(
    backend: &B,
    waits: &mut Vec<(Rc<B::Fence>, u64)>,
) {
    waits.retain(|(f, v)| backend.completed(f) < *v);
    if waits.len() <= 1 {
        return;
    }
    let mut dedup: Vec<(Rc<B::Fence>, u64)> = Vec::with_capacity(waits.len());
    for (f, v) in waits.drain(..) {
        if let Some((_, existing)) = dedup.iter_mut().find(|(ef, _)| Rc::ptr_eq(ef, &f)) {
            *existing = (*existing).max(v);
        } else {
            dedup.push((f, v));
        }
    }
    *waits = dedup;
}

/// Queue Signals and Waits, and CPU Signals, whose queue or fence the backend could not make
/// when the title asked (#486). [`Title::make_unmade`] makes them at a later pump.
#[derive(Default)]
struct Unmade {
    /// Tokens of [`QueuedAction::Unmade`] Signals.
    signals: Vec<usize>,
    /// Fence Waits by wait token.
    waits: HashMap<usize, UnmadeWait>,
    /// The value a CPU Signal set, by fence key: the fence is made at it.
    cpu: HashMap<usize, u64>,
    /// When the pump may ask the backend again (not at every poll the title spins on).
    retry_at: Option<std::time::Instant>,
    /// Ghost keys handed out so far ([`GHOST`]).
    ghosts: usize,
}

/// A fence Wait whose fence is not made yet.
struct UnmadeWait {
    /// The fence's key: its title fence, or a ghost key once the title released it ([`GHOST`]).
    key: usize,
    initial: u64,
    /// The title fence it was asked for (for the log).
    title: usize,
}

/// How long after the backend failed to make a queue or fence the pump asks it again.
const UNMADE_RETRY: std::time::Duration = std::time::Duration::from_millis(4);

/// The bit of a ghost key: the key of a fence the title released while Signals or Waits for it
/// were held, not made or not bound to it yet (`Title::ghost`). It keeps them paired with each
/// other and with nothing else, as the made path's `Rc` of the fence does. A title fence key is
/// an object address in user space, below 2^47, so it never has this bit.
const GHOST: usize = 1 << 63;

impl Unmade {
    fn value(&self, w: &UnmadeWait) -> u64 {
        self.cpu.get(&w.key).copied().unwrap_or(w.initial)
    }

    /// Whether a ghost has a kept CPU value (let go with the last item that refers to it).
    fn has_ghost_value(&self) -> bool {
        self.cpu.keys().any(|&k| k & GHOST != 0)
    }

    /// Whether any Signal or Wait refers to fence `key`.
    fn refers_to<B: PresentBackend + super::host::DescriptorBackend>(
        &self,
        key: usize,
        actions: &HashMap<usize, QueuedAction<B>>,
    ) -> bool {
        self.waits.values().any(|w| w.key == key)
            || (self.signals.iter()).any(
                |n| matches!(actions.get(n), Some(QueuedAction::Unmade(_, f, ..)) if *f == key),
            )
    }
}

/// Logs `what` with `error` the first time `flag` is set.
fn warn_once_with(flag: &AtomicBool, what: &str, error: &dyn std::fmt::Display) {
    if !flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(%error, "{what} (logged once)");
    }
}

/// The title fence wait token `token` waits on, its value, and a note when its backend fence is
/// not made ([`Unmade`]).
fn wait_fence<B: PresentBackend + super::host::DescriptorBackend>(
    backend: &B,
    waiting: &HashMap<usize, (usize, Rc<B::Fence>)>,
    unmade: &Unmade,
    token: usize,
) -> Option<(usize, u64, &'static str)> {
    if let Some((key, f)) = waiting.get(&token) {
        return Some((*key, backend.completed(f), ""));
    }
    let w = unmade.waits.get(&token)?;
    let note = match w.key & GHOST {
        0 => " (fence not made yet)",
        _ => " (fence released before it was made)",
    };
    Some((w.title, unmade.value(w), note))
}

type FlowSnap<T> = (u32, String, Rc<T>, u32, [usize; 3]);
type PendingEpochs<F> = VecDeque<(u64, Vec<(Rc<F>, u64)>)>;

pub struct Title<B: PresentBackend + super::host::DescriptorBackend> {
    pub host: NativeHost<B>,
    /// Host pipelines by title pipeline object, made at first use.
    pub pipelines: HashMap<usize, Pipe<B>>,
    /// Rectangle-output variants, separate from ordinary and guessed-strip pipelines.
    pub rect_pipes: HashMap<(usize, TargetFormats, bool), Pipe<B>>,
    /// Host pipelines of the console's pipelines (whose state names no target formats) by title
    /// pipeline object and the targets of the draw ([`super::console_state`]).
    pub console_pipes: HashMap<(usize, TargetFormats), Pipe<B>>,
    /// Host pipelines of compute pipelines dispatched with thread counts (`DispatchX`), whose
    /// shader is translated for that, by title pipeline object.
    pub thread_pipes: HashMap<usize, Pipe<B>>,
    /// `BAREMETAL_TRACE_FLOW_SNAP`: copies of a colour target made on the GPU in the middle of a
    /// captured frame (sequence number, what the copy follows, the copy, format, [width, height, depth]).
    pub flow_snaps: Vec<FlowSnap<B::Texture>>,
    /// What the shader path did, and refused.
    pub shaders: super::shaders::ShaderStats,
    /// How long a new pipeline may hold the frame while Metal compiles it (`glue::compile_wait`);
    /// past it the pipeline is put off (`ShaderStats::put_off`).
    pub compile_wait: std::time::Duration,
    pub(super) libraries: super::shaders::Libraries<B>,
    pub(super) textures: super::textures::Textures<B>,
    /// The byte budget of host texture copies ([`Self::keep_to_budget`]).
    pub(super) budget: super::textures::Budget,
    /// GPU-written textures waiting to be copied back into title memory.
    pub(super) back: super::textures::Back<B>,
    /// Keys of textures realized but not yet uploaded once.
    pub(super) unloaded: HashSet<usize>,
    /// Keys of textures marked GPU-owned by an enhanced barrier (`UNDEFINED` or `DISCARD`).
    pub(super) barrier_owned: HashSet<usize>,
    /// Barrier-owned textures already cleared on pre-write `Map` that may still be `Unmap`-ped.
    pub(super) barrier_mapped: HashSet<usize>,
    /// Submission sync serial advanced by `Title::sync_jobs_within`, used to expire `hot_keys`
    /// after `HOT` submissions even when a round-robin probe budget cannot visit all of them.
    pub(super) sync_serial: u64,
    /// Held segments by address: a weak handle (so the address cannot be reused while listed) and
    /// the `sync_serial` they were last scanned for heap-drawn textures at and what that found (`BAREMETAL_BAKE_RESCAN_AGE`).
    /// What the last full ensure of each heap entry (heap start, index) left (`BAREMETAL_ENSURE_MEMO`).
    #[cfg(target_os = "macos")]
    pub(super) ensure_memo: HashMap<(u64, usize), super::textures::bake::EnsureMemo>,
    #[cfg(target_os = "macos")]
    pub(super) ensure_dense: baremetal_core::fast_hash::HashMap<u64, super::textures::bake::EnsureSlotMap>,
    #[cfg(target_os = "macos")]
    pub(super) ensure_slow_scratch: Vec<(usize, [u8; 12])>,
    #[cfg(target_os = "macos")]
    pub(super) ensure_tex_scratch: Vec<(usize, [u8; 12], usize, Option<(u64, [u32; 14])>)>,
    #[cfg(target_os = "macos")]
    pub(super) bake_scan_scratch: Option<super::textures::bake::HeapDrawScan<B>>,
    /// Persistent 4-slot parallel `sync_named` list-scan workers (capacity retained across submits).
    #[cfg(target_os = "macos")]
    pub(super) bake_scan_workers: Option<Box<[super::textures::bake::HeapDrawScan<B>; 6]>>,
    /// Recycled parallel list-scan table/CBV claim maps (cleared via `clear_reuse` each take).
    #[cfg(target_os = "macos")]
    pub(crate) shared_table_dedup: Option<super::textures::bake::SharedTableScanDedup>,
    #[cfg(target_os = "macos")]
    pub(super) held_scan_scratch: Option<super::textures::bake::HeapDrawScan<B>>,
    pub(super) held_reval_scratch: super::textures::bake::HeldRevalScratch<B>,
    #[cfg(target_os = "macos")]
    pub(super) held_scanned: HashMap<usize, (std::rc::Weak<NativeList<B>>, u64, super::textures::bake::HeapFound<B>, u64, Vec<super::textures::bake::BufRec>, u32, super::textures::bake::HeldDeps<B>)>,
    /// Validated per-segment held-scan seeds stashed by `packet_prep::bake::apply` and consumed
    /// (or discarded on any mismatch) by the matching `submit_with_signals`.
    #[cfg(target_os = "macos")]
    pub(super) prepared_held_seeds: Option<super::textures::bake::PreparedHeldSeeds<B>>,
    /// Keys of textures currently in the fast per-submission probe set (`hot_until > 0`).
    pub(super) hot_keys: Vec<usize>,
    /// Round-robin cursor into `hot_keys` when the time budget ends before all are probed.
    pub(super) hot_cursor: usize,
    /// Rotating cursor over the newly-streamed (`uploads <= 1`) tail of `hot_keys` so unchanged
    /// tail textures never starve older fresh textures or `hot_cursor` round-robin under tight budgets.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fresh_cursor: usize,
    /// The frame the probes last ran in and the time they took in it (`BAREMETAL_PROBE_PER_FRAME`).
    pub(super) probe_frame: (u64, std::time::Duration),
    /// The frame whose one round of probes was taken (`BAREMETAL_PROBE_ONCE_A_FRAME`).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) probe_round_frame: u64,
    #[cfg(target_os = "macos")]
    pub(super) write_audit: super::textures::write_watch::Audit,
    /// Keys of textures whose last upload was blank, probed after `hot_keys` until written.
    pub(super) blank_keys: Vec<usize>,
    pub(super) blank_cursor: usize,
    /// Keys of UI glyph/alpha atlases (`Tracked::is_glyph_cache` or `is_blank_glyph_cache`),
    /// probed whole at most once per frame (#229).
    pub(super) glyph_keys: Vec<usize>,
    pub(super) glyph_cursor: usize,
    pub(super) glyph_probe_frame: u64,
    /// Reusable scratch buffer for hot-texture probes (avoids per-submission allocations).
    pub(super) probe_buf: Vec<u8>,
    /// Where `Present` shows frames, if the app gave a layer.
    pub(super) surface: Option<Rc<B::Surface>>,
    /// Title textures no view has named yet.
    pub(super) pending: HashMap<usize, super::textures::TextureInfo>,
    /// Textures placed in title memory (no resource object), by address: their key and pool.
    pub(super) placed: std::collections::BTreeMap<u64, (usize, usize)>,
    /// The largest placed texture's size: how far before an address a placed texture over it can
    /// start ([`Self::texture_placed`]).
    pub(super) placed_reach: u64,
    /// Title textures whose host texture is another's, laid out identically over the same memory
    /// ([`Self::realize`]): that other key (in `textures`), and their own description.
    pub(super) copies_of: HashMap<usize, (usize, super::textures::TextureInfo)>,
    /// Keys in `textures` by the title memory they start at.
    pub(super) at_memory: HashMap<usize, Vec<usize>>,
    /// Keys in `textures` by their contiguous physical `(pool_id, pool_offset)` start.
    pub(super) at_pool: HashMap<(usize, u64), Vec<usize>>,
    /// [`PoolTable::generation`] last checked for pool-alias sharing invalidation (`refresh_pool_aliases`).
    pub(super) pool_alias_gen: u64,
    /// Live sampled textures whose leading unmapped fine mips were trimmed on creation, plus the
    /// [`PoolTable::generation`] last checked for newly mapped fine mips (`upgrade_trimmed_textures`).
    pub(super) trimmed: HashSet<usize>,
    pub(super) trimmed_queue: Vec<usize>,
    pub(super) trimmed_pool_gen: u64,
    /// `BAREMETAL_COLD_HEAP_EVICT=1` (off by default): allow `keep_to_budget` to evict
    /// memory-only textures still shown by descriptor heap entries once idle and retired.
    pub(super) cold_heap_evict: bool,
    /// Monotonic GPU submission epoch advanced on each executed piece, and the highest epoch whose
    /// in-flight work has completed across all queues.
    pub(super) gpu_epoch: u64,
    pub(super) retired_epoch: u64,
    pub(super) queue_fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    pub(super) pending_epochs: PendingEpochs<B::Fence>,
    /// Keys whose host texture keeps every level whatever `BAREMETAL_TEXTURE_DROP_TOP_MIP` says: a
    /// GPU copy named a level it would have been made without ([`Self::full_levels`]).
    pub(super) full: HashSet<usize>,
    /// Textures a draw that takes views from the heap at indices in its constants named, with the
    /// submission (`sync_serial`) it was recorded before (`textures/bake.rs`): kept meanwhile.
    pub(super) heap_read: HashMap<usize, u64>,
    /// Resource objects the GPU writes whose texture placed views over the same memory cannot
    /// show (block-compressed views of plain texels of the block's size): the views' keys, and
    /// the submission (`sync_serial`) through which the object's texture is copied into theirs
    /// ([`Self::alias_copies`]).
    pub(super) alias_copies: HashMap<usize, (Vec<usize>, u64)>,
    /// Placed copies another placement covered, mapped to the displacing key; given up once safe
    /// ([`Self::give_up_covered`]).
    pub(super) covered: HashMap<usize, usize>,
    /// The covered copies [`Self::give_up_covered`] has still to check in its current sweep.
    pub(super) covered_queue: Vec<usize>,
    /// Give up covered copies by clearing the entries that show them, unless
    /// `BAREMETAL_COVERED_CLEAR=0` (upstream's wait: a covered copy goes once no entry shows it).
    /// Neither is right: clearing nulls textures the title samples, and the wait's extra copies
    /// came with GPU hangs as the opening cutscene starts (docs/native-host.md, "The opening
    /// cutscene's outfit"; "Interior lighting after the merge", cause 2).
    pub(super) covered_clear: bool,
    pub(super) covered_history: super::textures::CoveredHistory,
    /// When `BAREMETAL_TRACE_MEMORY` last logged ([`Self::trace_memory`]).
    pub(super) memory_logged: Option<std::time::Instant>,
    /// `BAREMETAL_PLACED_AGAIN=1`: a description placed again over other bytes than its copy holds
    /// is read again at once ([`Self::placed_again`]). Off by default: not shown to help in a
    /// run, and it writes into host textures work in flight may use (docs/native-host.md, "The
    /// opening cutscene's outfit").
    pub(super) reread_placed: bool,
    /// What `BAREMETAL_TRACE_STALE` remembers between its checks.
    pub(super) stale: super::textures::StaleAudit,
    /// Resource objects whose host texture placed views name too: each view's address, key and
    /// description.
    pub(super) shared: HashMap<usize, Vec<(u64, usize, super::textures::TextureInfo)>>,
    pub(super) shared_by_view: HashMap<usize, usize>,
    #[cfg(target_os = "macos")]
    pub(super) upload_in_flight: bool,
    pub(super) handles: super::fence_access::Factories<B>,
    queues: HashMap<usize, Rc<B::Queue>>,
    fences: HashMap<usize, Rc<B::Fence>>,
    /// Monotonic version bumped whenever `fences` or `requested` changes so off-TITLE fence
    /// snapshot publication skips cloning unchanged Metal fence handles on `TitleGuard::drop`.
    #[cfg(target_os = "macos")]
    fences_version: u64,
    /// Host-only fence used by `signal_internal` / `poll_internal`: not a title COM fence, so
    /// never inserted into `fences` or returned by [`Self::completed`].
    #[cfg(target_os = "macos")]
    internal_fence: Option<Rc<B::Fence>>,
    pub(super) held: Held<Rc<NativeList<B>>>,
    /// Held segments already pre-prepared at `(pool_generation, resources_epoch)`, keyed by
    /// `Rc::as_ptr` with a `Weak` guard so reused addresses cannot falsely hit.
    prepared_held: HashMap<usize, (std::rc::Weak<NativeList<B>>, u64, u64)>,
    #[cfg(target_os = "macos")]
    timer_pump_handoff: super::timer_wake::PumpHandoff,
    /// Operations held behind work, indexed by the token in a FIFO Signal item.
    actions: HashMap<usize, QueuedAction<B>>,
    next_action: usize,
    /// The highest value each fence was told to reach, and when that changed (diagnostics).
    requested: HashMap<usize, (u64, std::time::Instant)>,
    /// Unique wait tokens retain fence instances independently of title address reuse, with the
    /// title fence key they were made for (diagnostics).
    waiting: HashMap<usize, (usize, Rc<B::Fence>)>,
    /// Bounded, error-safe intra-frame GPU `encodeWaitForEvent` lowering state.
    lower: std::cell::RefCell<GpuWaitLowering<B>>,
    /// What the backend could not make yet (#486).
    unmade: Unmade,
    /// Backend fences of ghost keys ([`GHOST`]): not title fences, so not in `fences`.
    ghosts: HashMap<usize, Rc<B::Fence>>,
    /// How long a queue head may stay held before its wait is broken (`BAREMETAL_HOLD_LIMIT`,
    /// seconds; unset or `0`, the default, never breaks). See [`Self::pump`].
    pub(super) hold_limit: Option<std::time::Duration>,
    /// Presents actually executed (`try_present` completed) since the last `TITLE`-unlock drain.
    #[cfg(target_os = "macos")]
    completed_presents: u32,
    pub stats: Stats,
}

/// How long a signal or present must have been held for `BAREMETAL_TRACE_HOLD` to log it.
const TRACE_ACTION_HOLD: std::time::Duration = std::time::Duration::from_secs(1);

/// `BAREMETAL_HOLD_LIMIT` read as a limit: none when unset, `0` or not a number. Off by default:
/// in a world load (M5 Max, 2026-11-28) waits that went on by themselves were held for up to
/// 29.6 s, and a 20 s limit broke one of them, after which the run drew no frame again.
fn parse_hold_limit(value: Option<&str>) -> Option<std::time::Duration> {
    match value.and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => None,
        Some(n) => Some(std::time::Duration::from_secs(n)),
    }
}

/// A wait token's title fence, its value and a note ([`wait_fence`]).
type FenceOf<'a> = &'a dyn Fn(usize) -> Option<(usize, u64, &'static str)>;

/// What holds a queue head, for the log: a value wait's address, comparison, reference, mask and
/// current value; a fence wait's title fence, value and how far the GPU got.
fn hold_text(kind: &HoldKind, read: &dyn Fn(u64, u8) -> Option<u64>, fence: FenceOf) -> String {
    match kind {
        HoldKind::Value(waits) => {
            let waits: Vec<String> = waits
                .iter()
                .map(|w| {
                    format!(
                        "{:#x} cmp {} ref {:#x} mask {:#x} now {:?}",
                        w.address,
                        w.comparison,
                        w.reference,
                        w.mask,
                        read(w.address, w.bytes)
                    )
                })
                .collect();
            format!("value wait {waits:?}")
        }
        HoldKind::Fence { token, value } => match fence(*token) {
            Some((key, done, note)) => {
                format!("fence {key:#x} wait for {value}, GPU at {done}{note}")
            }
            None => format!("fence wait for {value} (fence gone)"),
        },
        HoldKind::Action { .. } => "a signal or present not queued yet".to_string(),
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    pub fn new(backend: B, memory: Arc<PoolTable>) -> Self {
        let host = NativeHost::with_memory(backend, memory);
        let mut back = super::textures::Back::default();
        back.set_mode(&host, super::textures::BackMode::from_env());
        Title {
            host,
            pipelines: Default::default(),
            rect_pipes: Default::default(),
            console_pipes: Default::default(),
            thread_pipes: Default::default(),
            flow_snaps: Vec::new(),
            shaders: Default::default(),
            compile_wait: std::time::Duration::MAX,
            libraries: Default::default(),
            textures: Default::default(),
            budget: Default::default(),
            back,
            unloaded: Default::default(),
            barrier_owned: Default::default(),
            barrier_mapped: Default::default(),
            sync_serial: 0,
            #[cfg(target_os = "macos")]
            ensure_memo: Default::default(),
            #[cfg(target_os = "macos")]
            ensure_dense: Default::default(),
            #[cfg(target_os = "macos")]
            ensure_slow_scratch: Vec::new(),
            #[cfg(target_os = "macos")]
            ensure_tex_scratch: Vec::new(),
            #[cfg(target_os = "macos")]
            bake_scan_scratch: None,
            #[cfg(target_os = "macos")]
            bake_scan_workers: None,
            #[cfg(target_os = "macos")]
            shared_table_dedup: None,
            #[cfg(target_os = "macos")]
            held_scan_scratch: None,
            held_reval_scratch: Default::default(),
            #[cfg(target_os = "macos")]
            held_scanned: Default::default(),
            #[cfg(target_os = "macos")]
            prepared_held_seeds: None,
            hot_keys: Vec::new(),
            hot_cursor: 0,
            fresh_cursor: 0,
            probe_frame: (u64::MAX, std::time::Duration::ZERO),
            probe_round_frame: u64::MAX,
            #[cfg(target_os = "macos")]
            write_audit: Default::default(),
            blank_keys: Vec::new(),
            blank_cursor: 0,
            glyph_keys: Vec::new(),
            glyph_cursor: 0,
            glyph_probe_frame: u64::MAX,
            probe_buf: Vec::new(),
            surface: None,
            pending: Default::default(),
            placed: Default::default(),
            shared: Default::default(),
            shared_by_view: Default::default(),
            #[cfg(target_os = "macos")]
            upload_in_flight: false,
            placed_reach: 0,
            copies_of: Default::default(),
            at_memory: Default::default(),
            at_pool: Default::default(),
            pool_alias_gen: 0,
            trimmed: Default::default(),
            trimmed_queue: Vec::new(),
            trimmed_pool_gen: 0,
            cold_heap_evict: std::env::var("BAREMETAL_COLD_HEAP_EVICT").as_deref() == Ok("1"),
            gpu_epoch: 0,
            retired_epoch: 0,
            queue_fences: Default::default(),
            pending_epochs: VecDeque::new(),
            full: Default::default(),
            heap_read: Default::default(),
            alias_copies: Default::default(),
            covered: Default::default(),
            covered_queue: Default::default(),
            covered_clear: std::env::var("BAREMETAL_COVERED_CLEAR").as_deref() != Ok("0"),
            covered_history: Default::default(),
            memory_logged: None,
            reread_placed: std::env::var("BAREMETAL_PLACED_AGAIN").as_deref() == Ok("1"),
            stale: Default::default(),
            handles: Default::default(),
            queues: Default::default(),
            fences: Default::default(),
            #[cfg(target_os = "macos")]
            fences_version: 1,
            #[cfg(target_os = "macos")]
            internal_fence: None,
            requested: Default::default(),
            waiting: Default::default(),
            lower: std::cell::RefCell::new(GpuWaitLowering::default()),
            unmade: Unmade::default(),
            ghosts: Default::default(),
            hold_limit: parse_hold_limit(std::env::var("BAREMETAL_HOLD_LIMIT").ok().as_deref()),
            #[cfg(target_os = "macos")]
            completed_presents: 0,
            held: Held::new(),
            prepared_held: Default::default(),
            #[cfg(target_os = "macos")]
            timer_pump_handoff: Default::default(),
            actions: Default::default(),
            next_action: 0,
            stats: Stats::default(),
        }
    }

    fn queue(&mut self, key: usize) -> Result<Rc<B::Queue>, String> {
        if let Some(q) = self.queues.get(&key) {
            return Ok(q.clone());
        }
        let q = Rc::new((self.handles.queue)(&self.host.backend, key)?);
        self.queues.insert(key, q.clone());
        Ok(q)
    }

    fn bump_fences_version(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.fences_version = self.fences_version.wrapping_add(1).max(1);
        }
    }

    /// The backend fence of title fence `key`, made with `initial` the first time.
    pub fn fence(&mut self, key: usize, initial: u64) -> Result<Rc<B::Fence>, String> {
        if let Some(f) = self.fences.get(&key) {
            return Ok(f.clone());
        }
        // At the value a CPU Signal gave it while it could not be made (#486).
        let at = self.unmade.cpu.get(&key).copied().unwrap_or(initial);
        let f = Rc::new((self.handles.fence)(&self.host.backend, key, at)?);
        self.unmade.cpu.remove(&key);
        self.fences.insert(key, f.clone());
        self.bump_fences_version();
        Ok(f)
    }

    /// The title released fence `key`.
    pub fn forget_fence(&mut self, key: usize) {
        (self.handles.pause)();
        if !self.unmade.signals.is_empty() || !self.unmade.waits.is_empty() {
            // Held items take the fence if it was made since (without asking the backend), and
            // what is left moves to a ghost key.
            self.make_unmade(false);
            self.ghost(key);
        }
        let mut changed = false;
        if let Some(f) = self.fences.remove(&key) {
            self.lower.borrow_mut().committed_signals.remove(&(Rc::as_ptr(&f) as usize));
            changed = true;
        }
        changed |= self.requested.remove(&key).is_some();
        if changed {
            self.bump_fences_version();
        }
        // A CPU Signal kept for it and not moved to a ghost: a new fence at the address has none.
        self.unmade.cpu.remove(&key);
    }

    /// Moves the held Signals and Waits (and a kept CPU Signal) of title fence `key`, which the
    /// title released, to a new ghost key ([`GHOST`]), with the backend fence if it was made: a
    /// new fence at the same address must not take them, and they still pair with each other.
    fn ghost(&mut self, key: usize) {
        if !self.unmade.refers_to(key, &self.actions) {
            return;
        }
        let ghost = GHOST | self.unmade.ghosts;
        self.unmade.ghosts += 1;
        for n in &self.unmade.signals {
            if let Some(QueuedAction::Unmade(_, f, ..)) = self.actions.get_mut(n)
                && *f == key
            {
                *f = ghost;
            }
        }
        for w in self.unmade.waits.values_mut().filter(|w| w.key == key) {
            w.key = ghost;
        }
        if let Some(v) = self.unmade.cpu.remove(&key) {
            self.unmade.cpu.insert(ghost, v);
        }
        if let Some(f) = self.fences.get(&key) {
            self.ghosts.insert(ghost, f.clone());
        }
    }

    /// The backend fence of held item key `key` (a title fence, or a ghost: [`GHOST`]), made with
    /// `initial` (or a kept CPU Signal's value) when `create`; else only one that exists.
    fn unmade_fence(&mut self, key: usize, initial: u64, create: bool) -> Option<Rc<B::Fence>> {
        if key & GHOST == 0 {
            return match create {
                true => self.fence(key, initial).ok(),
                false => self.fences.get(&key).cloned(),
            };
        }
        if let Some(f) = self.ghosts.get(&key) {
            return Some(f.clone());
        }
        if !create {
            return None;
        }
        let at = self.unmade.cpu.get(&key).copied().unwrap_or(initial);
        let f = Rc::new(self.host.backend.create_fence(at).ok()?);
        self.unmade.cpu.remove(&key);
        self.ghosts.insert(key, f.clone());
        Some(f)
    }

    /// The title released queue `key`; held work stays held (the title does not do it).
    pub fn forget_queue(&mut self, key: usize) {
        self.queues.remove(&key);
        self.back.forget_queue(key);
        self.lower.borrow_mut().value_fences.remove(&key);
    }

    /// Every title fence with a backend fence and the value it has completed: what the title's own
    /// copy of the value (read from memory) is raised to.
    pub fn completed(&mut self) -> Vec<(usize, u64)> {
        (self.handles.pause)();
        if self.fences.is_empty() {
            self.copy_back_counted();
            return Vec::new();
        }
        let mut values = Vec::with_capacity(self.fences.len());
        for (&k, f) in &self.fences {
            values.push((k, self.host.backend.completed(f)));
        }
        for &(key, done) in &values {
            if self.requested.get(&key).is_some_and(|&(want, _)| done >= want) {
                self.requested.remove(&key);
                self.bump_fences_version();
            }
        }
        // After the values are read: the work they cover is done, so what it wrote is in title
        // memory before the title sees them.
        self.copy_back_counted();
        values
    }

    /// [`Self::copy_back`], counted on the frame line: `copy_back` (time), `copy_back_bytes` (#2).
    fn copy_back_counted(&mut self) {
        (self.handles.pause)();
        // Skip Metric::CopyBack + pending scan when the back queue is empty.
        if !self.back.has_pending() {
            return;
        }
        #[cfg(target_os = "macos")]
        let (_timer, bytes) = (Timer::new(Metric::CopyBack), self.stats.copied_back_bytes);
        self.copy_back();
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(
            Metric::CopyBackBytes,
            self.stats.copied_back_bytes - bytes,
        );
    }

    /// Fence `key`'s completed value (made with `initial` if it has no backend fence yet).
    pub fn fence_value(&mut self, key: usize, initial: u64) -> u64 {
        (self.handles.pause)();
        let value = match self.fence(key, initial) {
            Ok(f) => self.host.backend.completed(&f),
            Err(_) => self.unmade.cpu.get(&key).copied().unwrap_or(initial),
        };
        // As in `completed`: read first, then copy back.
        self.copy_back_counted();
        value
    }

    /// `ID3D12Fence::Signal`: the value is reached now; queues waiting for it go on.
    pub fn signal_cpu(&mut self, key: usize, initial: u64, value: u64) {
        (self.handles.pause)();
        match self.fence(key, initial) {
            Ok(f) => {
                self.host.backend.signal(&f, value);
                let ptr = Rc::as_ptr(&f) as usize;
                let mut lower = self.lower.borrow_mut();
                if lower.committed_signals.get(&ptr).is_some_and(|s| value < s.value) {
                    lower.committed_signals.remove(&ptr);
                }
                for waits in lower.pending_gpu_waits.values_mut() {
                    waits.retain(|(wf, wv)| !Rc::ptr_eq(wf, &f) || value >= *wv);
                }
                lower.pending_gpu_waits.retain(|_, waits| !waits.is_empty());
            }
            // Kept: the title reads it back, Waits for it go on, the fence is made at it (#486).
            Err(e) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                let what = "a CPU Signal's fence could not be made; its value is kept until the fence is made";
                warn_once_with(&LOGGED, what, &e);
                self.unmade.cpu.insert(key, value);
            }
        }
        self.pump();
    }

    /// Whether fence `key` reached `value`; pumps held work first, so that a wait for a fence
    /// signalled behind a memory-value wait can make progress when the caller polls.
    pub fn try_wait(&mut self, key: usize, initial: u64, value: u64) -> bool {
        self.pump();
        self.fence_value(key, initial) >= value
    }

    /// What blocks this thread until fence `key` reaches `value` (see `ComputeBackend::blocker`),
    /// when nothing is held that a pump could release: only GPU work in flight can signal it.
    pub fn blocker(&mut self, key: usize, initial: u64, value: u64) -> Option<Box<dyn FnOnce(u64) -> bool>> {
        if !self.held.is_empty() {
            return None;
        }
        let f = self.fence(key, initial).ok()?;
        self.host.backend.blocker(&f, value)
    }

    /// `ExecuteCommandLists` on title queue `queue`: the lists' segments join what the queue holds
    /// and whatever may run goes to the GPU.
    pub fn submit(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        let named = self.keep_named(segments.iter().map(|(l, _)| l));
        #[cfg(target_os = "macos")]
        self.keep_heap_draw_sources(segments.iter().map(|(l, _)| l));
        self.sync_dirty();
        self.submit_synced(queue, segments);
        self.let_named_go(named);
    }

    /// [`Self::submit`] once the textures are in step with title memory ([`Self::sync_dirty`]).
    pub fn submit_synced(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        self.submit_with_signals(queue, segments, &[]);
    }

    /// [`Self::submit_synced`] plus same-queue Signals enqueued before the one [`Self::pump`].
    pub(crate) fn submit_with_signals(
        &mut self,
        queue: usize,
        segments: Vec<(NativeList<B>, Vec<Wait>)>,
        signals: &[(usize, u64, u64)],
    ) {
        (self.handles.pause)();
        #[cfg(target_os = "macos")]
        let seed_pool_gen = self.host.memory().generation();
        #[cfg(target_os = "macos")]
        let mut seed_iter = self
            .prepared_held_seeds
            .take()
            .filter(|s| s.pool_gen == seed_pool_gen && s.entries.len() == segments.len())
            .map(|s| s.entries.into_iter());
        #[cfg(target_os = "macos")]
        let mut pending_seeds: Vec<(std::rc::Weak<NativeList<B>>, usize, super::textures::bake::PreparedHeldSeed<B>)> =
            Vec::new();
        let mut lower = self.lower.borrow_mut();
        for (list, waits) in segments {
            self.stats.segments += 1;
            let waits: Vec<ValueWait> = waits.into_iter().map(Into::into).collect();
            let seg = Rc::new(list);
            let ptr = Rc::as_ptr(&seg) as usize;
            #[cfg(target_os = "macos")]
            if let Some(seed) = seed_iter.as_mut().and_then(Iterator::next)
                && seg.cmds.len() == seed.expected_cmds
                && seg.has_heap_work()
            {
                pending_seeds.push((Rc::downgrade(&seg), ptr, seed));
            }
            if !waits.is_empty() {
                lower.segment_waits.insert(ptr, waits.clone());
            }
            let write_ranges = list_write_ranges(&seg);
            if !write_ranges.is_empty() {
                lower.held_write_ranges.insert(ptr, write_ranges);
            }
            if !seg.value_writes.is_empty() {
                lower.held_value_writes.insert(ptr, seg.value_writes.clone());
            }
            lower.queue_items.entry(queue).or_default().push_back(QueueItem::Segment(ptr));
            self.held.push(queue, Item::Segment(seg, waits));
        }
        drop(lower);
        // After the lists: what they wrote into objects that placed views of other formats read.
        if let Some(copies) = self.alias_copy_list() {
            self.stats.segments += 1;
            let seg = Rc::new(copies);
            let ptr = Rc::as_ptr(&seg) as usize;
            self.lower.borrow_mut().queue_items.entry(queue).or_default().push_back(QueueItem::Segment(ptr));
            self.held.push(queue, Item::Segment(seg, Vec::new()));
        }
        for &(fence, initial, value) in signals {
            self.enqueue_signal_no_pump(queue, fence, initial, value);
        }
        self.pump();
        #[cfg(target_os = "macos")]
        if !pending_seeds.is_empty() && self.host.memory().generation() == seed_pool_gen {
            let serial = self.sync_serial;
            for (weak, ptr, seed) in pending_seeds {
                if weak.strong_count() > 0 {
                    self.held_scanned.insert(
                        ptr,
                        (weak, serial, seed.found, seed.fp, seed.bufs, 0, seed.deps),
                    );
                }
            }
        }
    }

    /// `ID3D12CommandQueue::Signal`: retain the action at its queue's head
    /// until submission succeeds, including when no earlier work is held.
    pub fn signal_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        self.enqueue_signal_no_pump(queue, fence, initial, value);
        self.pump();
    }

    /// [`Self::signal_queue`] without the final [`Self::pump`] (for attach-to-work coalescing).
    pub(crate) fn enqueue_signal_no_pump(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        (self.handles.pause)();
        let r = self.requested.entry(fence).or_insert((0, std::time::Instant::now()));
        if value > r.0 {
            *r = (value, std::time::Instant::now());
            self.bump_fences_version();
        }
        let n = self.next_action;
        self.next_action += 1;
        // One the backend cannot make now is held in its place and made at a later pump: dropped,
        // the title waits for the value until its watchdog ends the run (#486).
        let action = match (self.queue(queue), self.fence(fence, initial)) {
            (Ok(q), Ok(f)) => QueuedAction::Signal(queue, q, f, value),
            (Err(e), _) | (_, Err(e)) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                let what = "a queue Signal's queue or fence could not be made; held until made";
                warn_once_with(&LOGGED, what, &e);
                self.unmade.signals.push(n);
                // Not later: a new failure must not put off the retry of older ones.
                (self.unmade.retry_at).get_or_insert(std::time::Instant::now() + UNMADE_RETRY);
                QueuedAction::Unmade(queue, fence, initial, value)
            }
        };
        self.actions.insert(n, action);
        self.lower.borrow_mut().queue_items.entry(queue).or_default().push_back(QueueItem::Action(n));
        self.held.push(queue, Item::Signal(n, 0));
    }

    /// Queues a host-only fence signal behind the work on `queue`, without adding the fence to
    /// `self.fences` (so [`Self::completed`] never reports a non-COM pointer to `sync_host`).
    #[cfg(target_os = "macos")]
    pub(crate) fn signal_internal(&mut self, queue: usize, value: u64) -> Result<(), String> {
        (self.handles.pause)();
        let q = self.queue(queue)?;
        let f = match &self.internal_fence {
            Some(f) => f.clone(),
            None => {
                let f = Rc::new(self.host.backend.create_fence(0)?);
                self.internal_fence = Some(f.clone());
                f
            }
        };
        let n = self.next_action;
        self.next_action += 1;
        self.actions.insert(n, QueuedAction::Signal(queue, q, f, value));
        self.lower.borrow_mut().queue_items.entry(queue).or_default().push_back(QueueItem::Action(n));
        self.held.push(queue, Item::Signal(n, 0));
        self.pump();
        Ok(())
    }

    /// Completed value of the host-only fence signalled by [`Self::signal_internal`].
    #[cfg(target_os = "macos")]
    pub(crate) fn poll_internal(&mut self) -> u64 {
        self.pump();
        self.internal_fence
            .as_ref()
            .map_or(0, |f| self.host.backend.completed(f))
    }

    /// Queue waits remain on the CPU unless the backend supports error-safe event waits and a
    /// bounded committed producer can safely satisfy them on the GPU (evaluated in [`Self::pump`]).
    pub fn wait_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        (self.handles.pause)();
        // A fence the backend cannot make now is at its initial value: the wait is held as usual
        // and its fence made at a later pump (#486).
        let made = self.fence(fence, initial);
        let done = match &made {
            Ok(f) => self.host.backend.completed(f),
            Err(e) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                let what = "a queue Wait's fence could not be made; its queue is held until it is";
                warn_once_with(&LOGGED, what, e);
                (self.unmade.retry_at).get_or_insert(std::time::Instant::now() + UNMADE_RETRY);
                self.unmade.cpu.get(&fence).copied().unwrap_or(initial)
            }
        };
        if self.held.holds_work(queue) || done < value {
            let token = self.next_action;
            self.next_action += 1;
            if let Ok(f) = made {
                self.waiting.insert(token, (fence, f));
            } else {
                let w = UnmadeWait {
                    key: fence,
                    initial,
                    title: fence,
                };
                self.unmade.waits.insert(token, w);
            }
            {
                let mut lower = self.lower.borrow_mut();
                lower.wait_meta.insert(token, (queue, value));
                lower.queue_items.entry(queue).or_default().push_back(QueueItem::FenceWait(token));
            }
            self.held.push(queue, Item::FenceWait(token, value));
        }
        self.pump();
    }

    /// Binds held Signals and Waits the backend could not make when the title asked
    /// ([`Unmade`]) to their queue and fence once those exist; with `create`, asks the backend to
    /// make them (else only those made since, by another call, are taken). The rest stay held.
    fn make_unmade(&mut self, create: bool) {
        for n in std::mem::take(&mut self.unmade.signals) {
            let Some(&QueuedAction::Unmade(queue, fence, initial, value)) = self.actions.get(&n)
            else {
                continue;
            };
            let made_q = match create {
                true => self.queue(queue).ok(),
                false => self.queues.get(&queue).cloned(),
            };
            let made = (made_q, self.unmade_fence(fence, initial, create));
            match made {
                (Some(q), Some(f)) => {
                    self.actions.insert(n, QueuedAction::Signal(queue, q, f, value));
                }
                _ => self.unmade.signals.push(n),
            }
        }
        let waits: Vec<(usize, usize, u64, usize)> = (self.unmade.waits.iter())
            .map(|(&token, w)| (token, w.key, w.initial, w.title))
            .collect();
        for (token, key, initial, title) in waits {
            if let Some(f) = self.unmade_fence(key, initial, create) {
                self.unmade.waits.remove(&token);
                self.waiting.insert(token, (title, f));
            }
        }
        // A ghost's fence and kept CPU value are let go once nothing held refers to it (the bound
        // ones hold its `Rc`).
        if !self.ghosts.is_empty() || self.unmade.has_ghost_value() {
            let Title {
                ghosts,
                unmade,
                actions,
                ..
            } = self;
            ghosts.retain(|&g, _| unmade.refers_to(g, actions));
            let dead: Vec<usize> = (unmade.cpu.keys().copied())
                .filter(|&k| k & GHOST != 0 && !unmade.refers_to(k, actions))
                .collect();
            for k in dead {
                unmade.cpu.remove(&k);
            }
        }
        if create {
            self.unmade.retry_at = Some(std::time::Instant::now() + UNMADE_RETRY);
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn publish_fence_access(&self) {
        super::fence_access::publish(|state| {
            state.pump_needed = self.holds() || self.host.holds_fills();
            state.copy_back = self.back.has_pending();
            state.unmade = !self.unmade.cpu.is_empty()
                || !self.unmade.waits.is_empty() || !self.unmade.signals.is_empty();
            let lower = self.lower.borrow();
            state.lower.clear();
            state.lower.extend(self.fences.iter().filter_map(|(&key, f)| {
                (lower.committed_signals.contains_key(&(Rc::as_ptr(f) as usize))
                    || lower.pending_gpu_waits.values().flatten().any(|(wait, _)| Rc::ptr_eq(f, wait)))
                .then_some(key)
            }));
        });
    }

    /// A conservative O(1) summary published before releasing TITLE. GPU completion can
    /// discharge these obligations but cannot create one; every producer holds TITLE.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_needed(&self) -> bool {
        !self.held.is_empty() || !self.requested.is_empty() || self.back.has_pending() || self.host.holds_fills()
    }

    /// Held queues or unpaid fills — timer may need `pump()` under TITLE.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_pump_needed(&self) -> bool {
        !self.held.is_empty() || self.host.holds_fills()
    }

    /// Guest-visible fence waits or pending copy-back — fence sync must stay timely.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_fence_wait_needed(&self) -> bool {
        !self.requested.is_empty() || self.back.has_pending()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn has_pending_copy_back(&self) -> bool { self.back.has_pending() }

    #[cfg(target_os = "macos")]
    pub(super) fn fences_snapshot_version(&self) -> u64 { self.fences_version }

    #[cfg(target_os = "macos")]
    pub(super) fn live_fences(&self) -> impl Iterator<Item = (usize, &B::Fence, Option<(u64, std::time::Instant)>)> + '_ {
        self.fences.iter().map(|(&k, f)| (k, &**f, self.requested.get(&k).copied()))
    }

    /// Work that can become ready without a Metal callback keeps the short retry.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_poll_needed(&self) -> bool {
        self.held.has_polling_head() || !self.unmade.waits.is_empty() || self.host.holds_fills()
    }

    /// Snapshot of held queue-head `(fence, target)` pairs ONLY when every non-empty held queue
    /// head is a pure `FenceWait` backed by a live backend fence, with no `holds_fills`, no
    /// `unmade` signals/waits, no `ghosts`, no `hold_limit`, and no already-committed producer
    /// signal eligible for GPU wait lowering. Returns `None` otherwise (fail-closed).
    #[cfg(target_os = "macos")]
    pub(super) fn held_fence_wait_heads(&self) -> Option<Vec<(Rc<B::Fence>, u64)>> {
        if self.host.holds_fills()
            || self.hold_limit.is_some()
            || !self.unmade.signals.is_empty()
            || !self.unmade.waits.is_empty()
            || !self.ghosts.is_empty()
            || self.unmade.has_ghost_value()
        {
            return None;
        }
        let heads = self.held.pure_fence_wait_heads()?;
        let lower = self.lower.borrow();
        let mut out = Vec::with_capacity(heads.len());
        for (token, target) in heads {
            let (_, fence) = self.waiting.get(&token)?;
            if lower
                .committed_signals
                .get(&(Rc::as_ptr(fence) as usize))
                .is_some_and(|sig| sig.value >= target)
            {
                return None;
            }
            out.push((Rc::clone(fence), target));
        }
        Some(out)
    }

    /// A timer pass may publish fences without running a queue pump. Failed
    /// submissions' held fills and explicit wait timeouts keep their cadence.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_should_pump(&mut self, submit_imminent: bool) -> bool {
        self.host.holds_fills()
            || (!self.held.is_empty()
                && self.timer_pump_handoff.should_run(submit_imminent && self.hold_limit.is_none()))
    }

    /// Runs the heads of held queues that may run, until none can.
    pub fn pump(&mut self) {
        #[cfg(target_os = "macos")]
        if self.upload_in_flight {
            return;
        }
        #[cfg(target_os = "macos")]
        self.timer_pump_handoff.pumped();
        #[cfg(target_os = "macos")]
        let _pump = Timer::counted(Metric::Pump, Metric::Pumps);
        // Value writes of a submission that never committed, held for a fence value (#484).
        if !self.held.is_empty() || self.host.holds_fills() {
            (self.handles.pause)();
        }
        // Only flush open Metal 4 batches after `pump_coalesced` if a queue head is still
        // genuinely blocked on a GPU memory `ValueWait` (never pre-flush on ready Segments/Signals,
        // which shattered every `OpenBatch` into ~1.19 submits/CB across 41k flushes).
        self.host.pay_held_fills();
        if self.held.is_empty() {
            if !self.prepared_held.is_empty() {
                self.prepared_held.clear();
            }
            return;
        }
        if !self.unmade.signals.is_empty()
            || !self.unmade.waits.is_empty()
            || !self.ghosts.is_empty()
            || self.unmade.has_ghost_value()
        {
            let create = self
                .unmade
                .retry_at
                .is_none_or(|at| std::time::Instant::now() >= at);
            self.make_unmade(create);
        }
        let Title {
            host,
            handles,
            queues,
            waiting,
            lower,
            unmade,
            held,
            hold_limit,
            actions,
            stats,
            back,
            textures,
            copies_of,
            budget,
            cold_heap_evict,
            gpu_epoch,
            retired_epoch,
            queue_fences,
            pending_epochs,
            #[cfg(target_os = "macos")]
            completed_presents,
            ..
        } = self;
        let memory = host.memory();
        let error_safe = host.backend.supports_error_safe_event_wait();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        let fence_of =
            |token: usize, waiting: &HashMap<usize, (usize, Rc<B::Fence>)>, unmade: &Unmade| {
                wait_fence(&host.backend, waiting, unmade, token)
            };
        // A last resort, set by hand, against a wait nothing will satisfy (a GPU that stopped
        // reporting, a value write that was lost): the title's watchdog ends the run some 25 s
        // after its fences stop moving (#10), so a head held past `hold_limit` goes on as if its
        // wait held. Off unless `BAREMETAL_HOLD_LIMIT` is set: slow waits that go on by themselves
        // can be held nearly as long ([`parse_hold_limit`]).
        // shortcut: host policy, not console behaviour (a console wait is never broken); logged as
        // an error each time, so a run that needs it shows it.
        if let Some(limit) = *hold_limit {
            for b in held.break_held_longer_than(limit) {
                stats.broken += 1;
                tracing::error!(
                    "a held wait was broken after {:.1?} (last resort, BAREMETAL_HOLD_LIMIT): queue {:#x}, {} held, {}",
                    b.held_for,
                    b.queue,
                    b.items,
                    hold_text(&b.kind, &read, &|t| fence_of(t, waiting, unmade))
                );
                let mut l = lower.borrow_mut();
                match b.kind {
                    HoldKind::Fence { token, .. } => {
                        waiting.remove(&token);
                        unmade.waits.remove(&token);
                        l.wait_meta.remove(&token);
                        if let Some(items) = l.queue_items.get_mut(&b.queue)
                            && items.front() == Some(&QueueItem::FenceWait(token))
                        {
                            items.pop_front();
                        }
                    }
                    HoldKind::Value(_) => {
                        if let Some(QueueItem::Segment(ptr)) =
                            l.queue_items.get(&b.queue).and_then(|items| items.front())
                        {
                            let ptr = *ptr;
                            l.segment_waits.remove(&ptr);
                        }
                    }
                    HoldKind::Action { .. } => {}
                }
            }
        }
        {
            let mut l = lower.borrow_mut();
            l.committed_signals.retain(|_, s| s.fence.strong_count() > 0);
            l.committed_value_writes
                .retain(|w| host.backend.completed(&w.fence) < w.fence_value);
        }
        let pump_read_with = |l: &GpuWaitLowering<B>, address: u64, bytes: u8| -> Option<u64> {
            let actual = read(address, bytes);
            if !error_safe || l.committed_value_writes.is_empty() {
                return actual;
            }
            // Collect all in-flight committed GPU writers overlapping `(address, bytes)`.
            let mut single: Option<&CommittedValueWrite<B>> = None;
            let mut chain_count = 0usize;
            let mut is_monotonic_chain = false;
            let mut chain_producer_q: Option<usize> = None;
            for cw in &l.committed_value_writes {
                if ranges_overlap(cw.address, u64::from(cw.bytes), address, u64::from(bytes)) {
                    if cw.ambiguous
                        || cw.address != address
                        || cw.bytes != bytes
                        || host.backend.completed(&cw.fence) >= cw.fence_value
                    {
                        return actual;
                    }
                    if chain_count == 0 {
                        single = Some(cw);
                        is_monotonic_chain = cw.monotonic_chain;
                        chain_producer_q = Some(cw.producer_queue_id);
                    } else {
                        if !cw.monotonic_chain || !is_monotonic_chain {
                            return actual;
                        }
                        if chain_producer_q != Some(cw.producer_queue_id) {
                            return actual;
                        }
                    }
                    chain_count += 1;
                }
            }
            let Some(first_cw) = single else {
                return actual;
            };
            // Check whether every waiting segment on `(address, bytes)` uses full-width
            // `GREATER_EQUAL` (`cmp == 7`), which is strictly preserved across monotonic same-queue
            // FIFO chains (while `EQUAL` / partial-mask waits require a unique in-flight writer).
            let mut all_waits_full_ge = true;
            let mut any_wait_here = false;
            for waits in l.segment_waits.values() {
                for w in waits {
                    if w.address == address && w.bytes == bytes {
                        any_wait_here = true;
                        if !is_full_ge_wait(w) {
                            all_waits_full_ge = false;
                        }
                    }
                }
            }
            if !any_wait_here {
                return actual;
            }
            let cw = if chain_count > 1 || is_monotonic_chain {
                if !all_waits_full_ge {
                    return actual;
                }
                let Some(cur) = actual else {
                    return actual;
                };
                // Pick the highest in-flight monotonic write within producer wait budget whose
                // pre-commit memory invariant still holds (`obs <= cur < cw.value`).
                let mut best: Option<&CommittedValueWrite<B>> = None;
                for c in &l.committed_value_writes {
                    if c.address == address
                        && c.bytes == bytes
                        && !c.ambiguous
                        && host.backend.completed(&c.fence) < c.fence_value
                        && c.observed_at_commit.is_some_and(|obs| cur >= obs && cur < c.value)
                        && producer_within_wait_budget(
                            &host.backend,
                            &c.producer_queue,
                            c.producer_commit_seq,
                        )
                    {
                        best = Some(c);
                    }
                }
                let Some(chosen) = best else {
                    return actual;
                };
                chosen
            } else {
                let c = first_cw;
                let mem_ok = match (actual, c.observed_at_commit) {
                    (Some(cur), Some(obs)) => {
                        cur == obs || (all_waits_full_ge && cur >= obs && cur < c.value)
                    }
                    _ => false,
                };
                if !mem_ok
                    || !producer_within_wait_budget(
                        &host.backend,
                        &c.producer_queue,
                        c.producer_commit_seq,
                    )
                {
                    return actual;
                }
                c
            };
            // No uncommitted held segment that can execute before this wait may write an
            // overlapping byte range. A segment waiting on `(address, bytes)` (and anything behind
            // it in the same FIFO queue) cannot run until the wait is satisfied, so its own
            // post-wait writes (e.g. ping-pong `Wait(addr == N)` -> `Write(addr = N+1)`) do not
            // conflict with the in-flight producer write. Likewise, for full-width `GREATER_EQUAL`
            // waits, a later monotonic `WriteValue` on the SAME FIFO producer queue can only raise
            // the counter further after `cw` completes and cannot falsify `>= ref`.
            let held_conflict = l.queue_items.iter().any(|(&q_id, items)| {
                for &item in items {
                    let QueueItem::Segment(seg_ptr) = item else {
                        continue;
                    };
                    if l.segment_waits.get(&seg_ptr).is_some_and(|waits| {
                        waits.iter().any(|w| w.address == address && w.bytes == bytes)
                    }) {
                        break;
                    }
                    if l.held_write_ranges.get(&seg_ptr).is_some_and(|ranges| {
                        ranges
                            .iter()
                            .any(|&(dst, len)| ranges_overlap(dst, len, address, u64::from(bytes)))
                    }) {
                        if all_waits_full_ge
                            && q_id == cw.producer_queue_id
                            && l.held_value_writes.get(&seg_ptr).is_some_and(|vws| {
                                let mut matched_mono = false;
                                let mut bad_vw = false;
                                for &(va, vb, vv) in vws {
                                    if ranges_overlap(va, u64::from(vb), address, u64::from(bytes)) {
                                        if va == address && vb == bytes && vv > cw.value {
                                            matched_mono = true;
                                        } else {
                                            bad_vw = true;
                                        }
                                    }
                                }
                                if !matched_mono || bad_vw {
                                    return false;
                                }
                                // Confirm every overlapping write range in this segment is just
                                // the 1-byte fills of that exact `(address, bytes)` write.
                                let total_overlap_bytes: u64 = l
                                    .held_write_ranges
                                    .get(&seg_ptr)
                                    .into_iter()
                                    .flatten()
                                    .filter(|&&(dst, len)| {
                                        ranges_overlap(dst, len, address, u64::from(bytes))
                                    })
                                    .map(|&(_, len)| len)
                                    .sum();
                                total_overlap_bytes == u64::from(bytes)
                            })
                        {
                            continue;
                        }
                        return true;
                    }
                }
                false
            });
            if held_conflict {
                return actual;
            }
            let mut any_needs_lower = false;
            for waits in l.segment_waits.values() {
                for w in waits {
                    if w.address == address && w.bytes == bytes {
                        let holds_now = w.holds(&|_, _| actual) == Some(true);
                        let holds_after = w.holds(&|_, _| Some(cw.value)) == Some(true);
                        if holds_now && !holds_after {
                            return actual;
                        }
                        if !holds_now && holds_after {
                            any_needs_lower = true;
                        }
                    }
                }
            }
            if any_needs_lower { Some(cw.value) } else { actual }
        };
        let pump_read = |address: u64, bytes: u8| -> Option<u64> {
            pump_read_with(&lower.borrow(), address, bytes)
        };
        let fence = |token: usize| match waiting.get(&token) {
            Some((_, f)) => {
                let completed = host.backend.completed(f);
                let mut l = lower.borrow_mut();
                if let Some(&(consumer_queue, target)) = l.wait_meta.get(&token) {
                    if completed >= target {
                        if let Some(items) = l.queue_items.get_mut(&consumer_queue) {
                            items.retain(|it| *it != QueueItem::FenceWait(token));
                        }
                        return completed;
                    }
                    // Lower to GPU `encodeWaitForEvent` strictly when:
                    // 1. `supports_error_safe_event_wait() == true`
                    // 2. producer CB is already committed (`committed_signals` hit matching `Rc` + `>= target`)
                    // 3. producer queue backlog is bounded (`queue_in_flight <= 2`)
                    // 4. wait is at consumer queue's head (no preceding segment in `piece`), every
                    //    leading `FenceWait` before the next `Segment`/`Action` is satisfied or
                    //    safely lowerable now, and that next `Segment`/`Action` is immediately
                    //    runnable now — so `pending_gpu_waits` drains in this same `pump()` pass
                    //    and never leaves orphaned waits across later pumps or rewinds.
                    if error_safe {
                        let can_lower_now = |tok: usize, l: &GpuWaitLowering<B>| -> bool {
                            let Some(&(_, want)) = l.wait_meta.get(&tok) else {
                                return false;
                            };
                            match waiting.get(&tok) {
                                Some((_, wf)) => {
                                    if host.backend.completed(wf) >= want {
                                        return true;
                                    }
                                    let ptr = Rc::as_ptr(wf) as usize;
                                    l.committed_signals.get(&ptr).is_some_and(|sig| {
                                        sig.fence.ptr_eq(&Rc::downgrade(wf))
                                            && sig.value >= want
                                            && producer_within_wait_budget(
                                                &host.backend,
                                                &sig.producer_queue,
                                                sig.producer_commit_seq,
                                            )
                                    })
                                }
                                None => unmade
                                    .waits
                                    .get(&tok)
                                    .is_some_and(|w| unmade.value(w) >= want),
                            }
                        };
                        let runnable_prefix = l.queue_items.get(&consumer_queue).is_some_and(|items| {
                            if items.front() != Some(&QueueItem::FenceWait(token)) {
                                return false;
                            }
                            let mut next_non_wait = None;
                            for &it in items.iter() {
                                match it {
                                    QueueItem::FenceWait(tok) => {
                                        if !can_lower_now(tok, &l) {
                                            return false;
                                        }
                                    }
                                    other => {
                                        next_non_wait = Some(other);
                                        break;
                                    }
                                }
                            }
                            match next_non_wait {
                                Some(QueueItem::Segment(seg_ptr)) => {
                                    l.segment_waits.get(&seg_ptr).is_none_or(|waits| {
                                        let r = |a: u64, b: u8| pump_read_with(&l, a, b);
                                        waits.iter().all(|w| w.holds(&r) != Some(false))
                                    })
                                }
                                Some(QueueItem::Action(action_id)) => {
                                    !unmade.signals.contains(&action_id)
                                }
                                _ => false,
                            }
                        });
                        if runnable_prefix {
                            if let Some(items) = l.queue_items.get_mut(&consumer_queue) {
                                items.pop_front();
                            }
                            l.pending_gpu_waits
                                .entry(consumer_queue)
                                .or_default()
                                .push((f.clone(), target));
                            return target;
                        }
                    }
                }
                completed
            }
            // Not made yet ([`Unmade`]): at its initial value or a CPU Signal's.
            None => {
                let val = unmade.waits.get(&token).map_or(0, |w| unmade.value(w));
                let mut l = lower.borrow_mut();
                if let Some(&(consumer_queue, target)) = l.wait_meta.get(&token)
                    && val >= target
                    && let Some(items) = l.queue_items.get_mut(&consumer_queue)
                {
                    items.retain(|it| *it != QueueItem::FenceWait(token));
                }
                val
            }
        };
        #[cfg(target_os = "macos")]
        let trace_heap = super::textures::bake::tracing_heap_draws();
        #[cfg(target_os = "macos")]
        let mut executed: Vec<Vec<Rc<NativeList<B>>>> = Vec::new();
        let actions_cell = std::cell::RefCell::new(std::mem::take(actions));
        let queues_cell = std::cell::RefCell::new(std::mem::take(queues));
        let can_attach_signal = |queue: usize, token: usize| -> bool {
            let acts = actions_cell.borrow();
            let Some(QueuedAction::Signal(q_key, q_action, _, _)) = acts.get(&token) else {
                return false;
            };
            if *q_key != queue {
                return false;
            }
            let qs = queues_cell.borrow();
            qs.get(&queue).is_some_and(|q| Rc::ptr_eq(q, q_action))
        };
        let mut execute_piece = |queue: usize,
                                 lists: Vec<Rc<NativeList<B>>>,
                                 mut gpu_waits: Vec<(Rc<B::Fence>, u64)>,
                                 attached_tokens: &[usize]| -> bool {
            if !lists.is_empty() {
                stats.pieces += 1;
            }
            // A queue the title released while its work was held, or one that could not be made
            // when the work came, is made now: dropped, the work lost its value writes (#532).
            let q = {
                let mut qs = queues_cell.borrow_mut();
                match qs.get(&queue) {
                    Some(q) => q.clone(),
                    None => match (handles.queue)(&host.backend, queue) {
                        Ok(q) => qs.entry(queue).or_insert(Rc::new(q)).clone(),
                        Err(e) => {
                            // Never reaches the GPU: paid on the CPU, as a submission that never
                            // committed is (`NativeHost::execute`).
                            let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
                            let paid = host.pay_fills_on_cpu(&refs);
                            stats.refused += 1;
                            tracing::warn!(error = %e, paid, "title work has no backend queue; its value writes were paid on the CPU");
                            return false;
                        }
                    },
                }
            };
            normalize_gpu_waits(&host.backend, &mut gpu_waits);
            if let Some(first) = lists.first()
                && !first.hw_rt_before.is_empty()
            {
                // Optional CPU sync (`BAREMETAL_HW_RT_WAIT_IDLE=1`); default uses GPU-only event ordering.
                static WAIT_IDLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *WAIT_IDLE.get_or_init(|| {
                    std::env::var("BAREMETAL_HW_RT_WAIT_IDLE").ok().as_deref() == Some("1")
                }) {
                    for (f, v) in &gpu_waits {
                        if host.backend.completed(f) < *v {
                            let _ = host.backend.wait(f, *v, 5_000_000_000);
                        }
                    }
                }
                (handles.hw_rt_drain)(host, Some(&*q), &first.hw_rt_before);
            }
            let wait_refs: Vec<(&Rc<B::Fence>, u64)> =
                gpu_waits.iter().map(|(f, v)| (f, *v)).collect();
            let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
            let track_epochs = !refs.is_empty() && *cold_heap_evict && budget.limit > 0;
            let executed_named = track_epochs.then(|| host.resources_named(refs.iter().copied()));
            let ours = if refs.is_empty() {
                None
            } else {
                back.next(host, queue)
            };
            let epoch_sig = if track_epochs {
                let entry = match queue_fences.entry(queue) {
                    std::collections::hash_map::Entry::Occupied(e) => Some(e.into_mut()),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        host.backend.create_fence(0).ok().map(|f| e.insert((Rc::new(f), 0)))
                    }
                };
                entry.map(|(f, v)| {
                    *v += 1;
                    (f.clone(), *v)
                })
            } else {
                None
            };
            let trailing_writes = if !refs.is_empty() && error_safe {
                extract_trailing_value_writes(&refs)
            } else {
                Vec::new()
            };
            // Snapshot pre-commit memory values before `host.execute` submits the CB to the GPU
            // so a fast GPU completion never races with `observed_at_commit`.
            let pre_commit_observed: Vec<Option<u64>> = trailing_writes
                .iter()
                .map(|&(address, bytes, _, _)| read_title(&memory, address, bytes))
                .collect();
            let value_sig = if !trailing_writes.is_empty() {
                let mut l = lower.borrow_mut();
                if !l.value_fences.contains_key(&queue)
                    && let Ok(f) = host.backend.create_fence(0)
                {
                    l.value_fences.insert(queue, (Rc::new(f), 0));
                }
                l.value_fences.get_mut(&queue).map(|(f, seq)| {
                    *seq += 1;
                    (f.clone(), *seq)
                })
            } else {
                None
            };
            let attached_owned: Vec<(usize, Rc<B::Fence>, u64)> = {
                let acts = actions_cell.borrow();
                attached_tokens
                    .iter()
                    .filter_map(|&tok| match acts.get(&tok) {
                        Some(QueuedAction::Signal(_, _, f, v)) => Some((tok, f.clone(), *v)),
                        _ => None,
                    })
                    .collect()
            };
            let mut signals: Vec<(&B::Fence, u64)> = Vec::with_capacity(
                usize::from(ours.is_some())
                    + usize::from(epoch_sig.is_some())
                    + usize::from(value_sig.is_some())
                    + attached_owned.len(),
            );
            if let Some((f, v)) = &ours {
                signals.push((&**f, *v));
            }
            if let Some((f, v)) = &epoch_sig {
                signals.push((&**f, *v));
            }
            if let Some((f, v)) = &value_sig {
                signals.push((&**f, *v));
            }
            for (_, f, v) in &attached_owned {
                signals.push((&**f, *v));
            }
            #[cfg(target_os = "macos")]
            if ours.is_some() {
                // Fail-closed before the CB is committed: off-TITLE fence publishing must not
                // expose completed fences ahead of `back.submitted` + `copy_back`.
                super::fence_access::note_copy_back_pending();
            }
            match host.execute(&q, &refs, &wait_refs, &signals) {
                Ok(()) => {
                    if !refs.is_empty() {
                        back.submitted(host, textures, ours);
                        if error_safe {
                            let mut l = lower.borrow_mut();
                            l.committed_value_writes
                                .retain(|w| host.backend.completed(&w.fence) < w.fence_value);
                            // Any Fill/Copy in this piece overlapping an earlier in-flight value write
                            // marks that earlier write ambiguous, EXCEPT when this piece is a clean
                            // strictly-monotonic same-queue `WriteValue` to the exact same slot.
                            if !l.committed_value_writes.is_empty() {
                                for list in &refs {
                                    for (dst, len) in list_write_ranges(list) {
                                        for cw in &mut l.committed_value_writes {
                                            if ranges_overlap(cw.address, u64::from(cw.bytes), dst, len) {
                                                let covered_by_mono = (len == 1
                                                    || (dst == cw.address && len == u64::from(cw.bytes)))
                                                    && Rc::ptr_eq(&cw.producer_queue, &q)
                                                    && trailing_writes.iter().any(|&(wa, wb, wv, wa_amb)| {
                                                        !wa_amb
                                                            && wa == cw.address
                                                            && wb == cw.bytes
                                                            && wv > cw.value
                                                            && dst >= wa
                                                            && dst < wa.saturating_add(u64::from(wb))
                                                    });
                                                if !covered_by_mono {
                                                    cw.ambiguous = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some((vf, seq)) = value_sig {
                                let producer_commit_seq =
                                    host.backend.queue_commit_progress(&q).map(|(c, _)| c);
                                for ((address, bytes, value, write_ambig), observed_at_commit) in
                                    trailing_writes.into_iter().zip(pre_commit_observed)
                                {
                                    let mut overlaps_existing = false;
                                    let mut monotonic_chain = false;
                                    for cw in &mut l.committed_value_writes {
                                        if ranges_overlap(
                                            cw.address,
                                            u64::from(cw.bytes),
                                            address,
                                            u64::from(bytes),
                                        ) {
                                            if !write_ambig
                                                && !cw.ambiguous
                                                && cw.address == address
                                                && cw.bytes == bytes
                                                && Rc::ptr_eq(&cw.producer_queue, &q)
                                                && value > cw.value
                                            {
                                                cw.monotonic_chain = true;
                                                monotonic_chain = true;
                                            } else {
                                                cw.ambiguous = true;
                                                overlaps_existing = true;
                                            }
                                        }
                                    }
                                    l.committed_value_writes.push(CommittedValueWrite {
                                        address,
                                        bytes,
                                        value,
                                        observed_at_commit,
                                        producer_queue_id: queue,
                                        producer_queue: q.clone(),
                                        producer_commit_seq,
                                        fence: vf.clone(),
                                        fence_value: seq,
                                        ambiguous: write_ambig || overlaps_existing,
                                        monotonic_chain,
                                    });
                                }
                            }
                        }
                        if let Some(named) = executed_named {
                            *gpu_epoch += 1;
                            let epoch = *gpu_epoch;
                            let serial = budget.serial;
                            for key in named {
                                let owner = copies_of.get(&key).map_or(key, |&(o, _)| o);
                                if let Some(t) = textures.get_mut(&owner) {
                                    t.used = serial;
                                    t.last_named_epoch = epoch;
                                }
                            }
                            if !queue_fences.is_empty() {
                                while let Some((_, fences)) = pending_epochs.front() {
                                    if !fences.iter().all(|(f, v)| host.backend.completed(f) >= *v) {
                                        break;
                                    }
                                    let (e, _) = pending_epochs.pop_front().expect("front exists");
                                    *retired_epoch = (*retired_epoch).max(e);
                                }
                                if pending_epochs.len() >= 256 {
                                    pending_epochs.pop_front();
                                }
                                pending_epochs
                                    .push_back((epoch, queue_fences.values().cloned().collect()));
                            }
                        }
                        #[cfg(target_os = "macos")]
                        if trace_heap {
                            executed.push(lists);
                        }
                    }
                    if !attached_owned.is_empty() {
                        let producer_commit_seq =
                            host.backend.queue_commit_progress(&q).map(|(c, _)| c);
                        let mut l = lower.borrow_mut();
                        let mut acts = actions_cell.borrow_mut();
                        for (tok, f, value) in &attached_owned {
                            let ptr = Rc::as_ptr(f) as usize;
                            let weak = Rc::downgrade(f);
                            if l.committed_signals
                                .get(&ptr)
                                .is_some_and(|s| s.fence.ptr_eq(&weak) && *value < s.value)
                            {
                                l.committed_signals.remove(&ptr);
                                for waits in l.pending_gpu_waits.values_mut() {
                                    waits.retain(|(wf, wv)| !Rc::ptr_eq(wf, f) || *value >= *wv);
                                }
                                l.pending_gpu_waits.retain(|_, waits| !waits.is_empty());
                            } else {
                                l.committed_signals.insert(
                                    ptr,
                                    CommittedSignal {
                                        fence: weak,
                                        producer_queue: q.clone(),
                                        producer_commit_seq,
                                        value: *value,
                                    },
                                );
                            }
                            if let Some(items) = l.queue_items.get_mut(&queue) {
                                items.retain(|it| *it != QueueItem::Action(*tok));
                            }
                            acts.remove(tok);
                        }
                    }
                    true
                }
                Err(e) => {
                    if refs.is_empty() {
                        if !gpu_waits.is_empty() {
                            lower.borrow_mut().pending_gpu_waits.insert(queue, gpu_waits);
                        }
                        tracing::warn!(error = %e, "a held fence signal batch was not queued; retaining it for retry");
                    } else {
                        host.take_written();
                        stats.refused += 1;
                        tracing::warn!(error = %e, "a piece of title work was refused");
                        if let Some((f, v)) = &epoch_sig {
                            host.backend.signal(f, *v);
                        }
                        if let Some((f, v)) = &value_sig {
                            host.backend.signal(f, *v);
                        }
                    }
                    false
                }
            }
        };
        let mut run = |queue: usize, lists: Vec<Rc<NativeList<B>>>, attached_tokens: &[usize]| -> bool {
            let mut cur_waits: Vec<(Rc<B::Fence>, u64)>;
            let mut per_seg_waits: Vec<(Rc<NativeList<B>>, Vec<(Rc<B::Fence>, u64)>)> =
                Vec::with_capacity(lists.len());
            {
                let mut l = lower.borrow_mut();
                cur_waits = l.pending_gpu_waits.remove(&queue).unwrap_or_default();
                for seg in lists {
                    let ptr = Rc::as_ptr(&seg) as usize;
                    l.held_write_ranges.remove(&ptr);
                    l.held_value_writes.remove(&ptr);
                    if let Some(items) = l.queue_items.get_mut(&queue) {
                        if items.front() == Some(&QueueItem::Segment(ptr)) {
                            items.pop_front();
                        } else {
                            items.retain(|it| *it != QueueItem::Segment(ptr));
                        }
                    }
                    let mut seg_gpu_waits = Vec::new();
                    if let Some(waits) = l.segment_waits.remove(&ptr)
                        && error_safe
                    {
                        for w in waits {
                            if w.holds(&read) == Some(false)
                                && let Some(cw) = l.committed_value_writes.iter().find(|cw| {
                                    !cw.ambiguous
                                        && cw.address == w.address
                                        && cw.bytes == w.bytes
                                        && host.backend.completed(&cw.fence) < cw.fence_value
                                        && w.holds(&|_, _| Some(cw.value)) == Some(true)
                                })
                            {
                                seg_gpu_waits.push((cw.fence.clone(), cw.fence_value));
                            }
                        }
                    }
                    per_seg_waits.push((seg, seg_gpu_waits));
                }
            }
            if per_seg_waits.is_empty() {
                return execute_piece(queue, Vec::new(), cur_waits, attached_tokens);
            }
            // Split the piece at any later segment that carries lowered GPU waits or per-list
            // ordered HW-RT build batches so earlier dispatches (skinning / instance updates)
            // land before BLAS/TLAS builds and later RTGI dispatches see the fresh structures.
            let mut cur_lists: Vec<Rc<NativeList<B>>> = Vec::new();
            for (seg, seg_waits) in per_seg_waits {
                if !cur_lists.is_empty()
                    && (!seg_waits.is_empty() || !seg.hw_rt_before.is_empty())
                {
                    let piece = std::mem::take(&mut cur_lists);
                    let waits = std::mem::take(&mut cur_waits);
                    let _ = execute_piece(queue, piece, waits, &[]);
                }
                cur_waits.extend(seg_waits);
                cur_lists.push(seg);
            }
            execute_piece(queue, cur_lists, cur_waits, attached_tokens)
        };
        let mut signal = |n: usize, _: u64| {
            let ok = {
                let acts = actions_cell.borrow();
                match acts.get(&n) {
                    Some(QueuedAction::Signal(q_key, q, f, value)) => {
                        let mut gpu_waits = lower
                            .borrow_mut()
                            .pending_gpu_waits
                            .remove(q_key)
                            .unwrap_or_default();
                        normalize_gpu_waits(&host.backend, &mut gpu_waits);
                        let wait_refs: Vec<(&Rc<B::Fence>, u64)> =
                            gpu_waits.iter().map(|(wf, wv)| (wf, *wv)).collect();
                        if let Err(e) = host.execute(q, &[], &wait_refs, &[(&**f, *value)]) {
                            if !gpu_waits.is_empty() {
                                lower.borrow_mut().pending_gpu_waits.insert(*q_key, gpu_waits);
                            }
                            tracing::warn!(error = %e, "a held fence signal was not queued; retaining it for retry");
                            false
                        } else {
                            let mut l = lower.borrow_mut();
                            let ptr = Rc::as_ptr(f) as usize;
                            let weak = Rc::downgrade(f);
                            if l.committed_signals
                                .get(&ptr)
                                .is_some_and(|s| s.fence.ptr_eq(&weak) && *value < s.value)
                            {
                                // A GPU rewind invalidates the earlier higher committed signal and any
                                // queued GPU wait above the rewound value.
                                l.committed_signals.remove(&ptr);
                                for waits in l.pending_gpu_waits.values_mut() {
                                    waits.retain(|(wf, wv)| !Rc::ptr_eq(wf, f) || *value >= *wv);
                                }
                                l.pending_gpu_waits.retain(|_, waits| !waits.is_empty());
                            } else {
                                let producer_commit_seq =
                                    host.backend.queue_commit_progress(q).map(|(c, _)| c);
                                l.committed_signals.insert(
                                    ptr,
                                    CommittedSignal {
                                        fence: weak,
                                        producer_queue: q.clone(),
                                        producer_commit_seq,
                                        value: *value,
                                    },
                                );
                            }
                            if let Some(items) = l.queue_items.get_mut(q_key) {
                                items.retain(|it| *it != QueueItem::Action(n));
                            }
                            true
                        }
                    }
                    Some(QueuedAction::Present(q_key, queue, surface, planes)) => {
                        let mut gpu_waits = lower
                            .borrow_mut()
                            .pending_gpu_waits
                            .remove(q_key)
                            .unwrap_or_default();
                        normalize_gpu_waits(&host.backend, &mut gpu_waits);
                        if !gpu_waits.is_empty() {
                            let wait_refs: Vec<(&Rc<B::Fence>, u64)> =
                                gpu_waits.iter().map(|(wf, wv)| (wf, *wv)).collect();
                            if let Err(e) = host.execute(queue, &[], &wait_refs, &[]) {
                                lower.borrow_mut().pending_gpu_waits.insert(*q_key, gpu_waits);
                                tracing::warn!(error = %e, "a held present wait was not queued; retaining it for retry");
                                return false;
                            }
                        }
                        let planes: Vec<&B::Texture> = planes.iter().map(|t| &**t).collect();
                        match host.backend.try_present(queue, surface, &planes) {
                            Ok(false) => false,
                            Ok(true) => {
                                if let Some(items) = lower.borrow_mut().queue_items.get_mut(q_key) {
                                    items.retain(|it| *it != QueueItem::Action(n));
                                }
                                #[cfg(target_os = "macos")]
                                {
                                    baremetal_metal::metal::note_frame_boundary();
                                    *completed_presents += 1;
                                }
                                true
                            }
                            Err(e) => {
                                tracing::warn!(error = %e, "a held present was not queued");
                                if let Some(items) = lower.borrow_mut().queue_items.get_mut(q_key) {
                                    items.retain(|it| *it != QueueItem::Action(n));
                                }
                                #[cfg(target_os = "macos")]
                                {
                                    baremetal_metal::metal::note_frame_boundary();
                                    *completed_presents += 1;
                                }
                                true
                            }
                        }
                    }
                    Some(QueuedAction::Unmade(..)) => false,
                    None => true,
                }
            };
            if ok {
                actions_cell.borrow_mut().remove(&n);
            }
            ok
        };
        let done = held.pump_coalesced(&mut CoalescedWorld {
            read: &pump_read,
            fence: &fence,
            can_attach_signal: &can_attach_signal,
            run: &mut run,
            signal: &mut signal,
        });
        *actions = actions_cell.into_inner();
        *queues = queues_cell.into_inner();
        #[cfg(target_os = "macos")]
        if held.has_value_wait_head() && baremetal_metal::has_any_mtl4_open_batch() {
            baremetal_metal::flush_mtl4_open_batches_now();
        }
        stats.waited += done.waited.len() as u64;
        #[cfg(target_os = "macos")]
        for (_, kind, held_for) in &done.released {
            use baremetal_metal::frame_time::{Wait, waited};
            let kind = match kind {
                HoldKind::Value(_) => Wait::HeldValue,
                HoldKind::Fence { .. } => Wait::HeldFence,
                HoldKind::Action { .. } => Wait::HeldAction,
            };
            waited(kind, *held_for);
        }
        if env_set!("BAREMETAL_TRACE_HOLD") {
            // Value and fence waits each time; a signal or present only once it has been held a
            // second: a present waits for a drawable most frames, and those lines would bury the
            // rest (a headless run of 3,200 frames had 3,202 of them against 31 value waits).
            for (queue, kind) in done.held.iter().filter(|(_, k)| !matches!(k, HoldKind::Action { .. })) {
                let what = hold_text(kind, &read, &|t| fence_of(t, waiting, unmade));
                tracing::info!("hold: queue {queue:#x} held on {what}");
            }
            for (queue, kind, held_for) in &done.released {
                if matches!(kind, HoldKind::Action { .. }) && *held_for < TRACE_ACTION_HOLD {
                    continue;
                }
                let what = hold_text(kind, &read, &|t| fence_of(t, waiting, unmade));
                tracing::info!("hold: queue {queue:#x} released after {held_for:.1?} ({what})");
            }
        }
        {
            let mut l = lower.borrow_mut();
            for token in done.retired_waits {
                waiting.remove(&token);
                unmade.waits.remove(&token);
                if let Some((q, _)) = l.wait_meta.remove(&token)
                    && let Some(items) = l.queue_items.get_mut(&q)
                {
                    items.retain(|it| *it != QueueItem::FenceWait(token));
                }
            }
            l.queue_items.retain(|_, items| !items.is_empty());
            l.committed_signals.retain(|_, s| s.fence.strong_count() > 0);
            l.committed_value_writes
                .retain(|w| host.backend.completed(&w.fence) < w.fence_value);
        }
        #[cfg(target_os = "macos")]
        if !executed.is_empty() {
            self.trace_heap_draws(&executed);
        }
        if self.held.is_empty() {
            if !self.prepared_held.is_empty() {
                self.prepared_held.clear();
            }
        } else {
            self.prepare_held_segments();
        }
    }

    /// Pre-prepares host-side tables and pool buffer wraps for segments currently held behind an
    /// unsatisfied fence or memory-value wait, so release only triggers encode and commit.
    /// Strictly read-only on `self.held`: never reorders, pops, or submits GPU work ahead of its
    /// queue FIFO or places an unsatisfied wait on Metal.
    pub(super) fn prepare_held_segments(&mut self) -> usize {
        use super::list::{Cmd, NativeHeap, Root};
        use baremetal_backend::resources::HeapKind;

        const PREP_AHEAD_PER_PUMP: usize = 8;

        self.prepared_held.retain(|_, (weak, _, _)| weak.strong_count() > 0);
        if self.held.is_empty() {
            return 0;
        }
        let memory = self.host.memory();
        let mem_gen = memory.generation();
        let res_epoch = self.host.resources_epoch();
        let mut prepared_heaps: Vec<*const NativeHeap<B>> = Vec::new();
        let mut prepared_addrs: Vec<u64> = Vec::new();
        let mut prepared = 0usize;

        for seg in self.held.segments() {
            if prepared >= PREP_AHEAD_PER_PUMP {
                break;
            }
            let key = Rc::as_ptr(seg) as usize;
            if self.prepared_held.get(&key).is_some_and(|(weak, g, e)| {
                weak.ptr_eq(&Rc::downgrade(seg)) && *g == mem_gen && *e == res_epoch
            }) {
                continue;
            }
            let mut needs_locks = false;
            let mut prep_heap = |h: &Rc<NativeHeap<B>>| {
                if h.kind != HeapKind::Resource {
                    return;
                }
                let ptr = Rc::as_ptr(h);
                if prepared_heaps.contains(&ptr) {
                    return;
                }
                prepared_heaps.push(ptr);
                let _ = self.host.memory_table(h);
                let _ = self.host.write_pairs(h);
            };
            let mut warm_pool_addr = |addr: u64| {
                if addr == 0 {
                    return;
                }
                let page = addr & !0xFFF;
                if prepared_addrs.contains(&page) {
                    return;
                }
                prepared_addrs.push(page);
                // Only warm addresses backed by a live pool so prep-ahead never creates stray
                // host-owned span buffers for unmapped or non-pool addresses.
                if memory.resolve(addr, 1).is_some() {
                    let _ = self.host.resolve(addr, 1);
                }
            };
            for cmd in &seg.cmds {
                match cmd {
                    Cmd::Dispatch { pso, root, heaps, indirect, count, .. } => {
                        if let Some(h) = &heaps.0 {
                            prep_heap(h);
                        }
                        if pso.binding.as_ref().is_some_and(|b| b.atomic_locks) {
                            needs_locks = true;
                        }
                        for r in root {
                            match r {
                                Some(Root::Table(h, _)) => prep_heap(h),
                                Some(Root::View(addr)) => warm_pool_addr(*addr),
                                _ => {}
                            }
                        }
                        if let Some(addr) = indirect {
                            warm_pool_addr(*addr);
                        }
                        if let Some((addr, _)) = count {
                            warm_pool_addr(*addr);
                        }
                    }
                    Cmd::Draw { binding, root, heaps, vertex, index, indirect, count, .. } => {
                        if let Some(h) = &heaps.0 {
                            prep_heap(h);
                        }
                        if binding.as_deref().is_some_and(|b| {
                            b.atomic_locks || b.ps.as_ref().is_some_and(|ps| ps.atomic_locks)
                        }) {
                            needs_locks = true;
                        }
                        for r in root {
                            match r {
                                Some(Root::Table(h, _)) => prep_heap(h),
                                Some(Root::View(addr)) => warm_pool_addr(*addr),
                                _ => {}
                            }
                        }
                        for &(_, addr, _) in vertex {
                            warm_pool_addr(addr);
                        }
                        if let Some((addr, _, _)) = index {
                            warm_pool_addr(*addr);
                        }
                        if let Some(addr) = indirect {
                            warm_pool_addr(*addr);
                        }
                        if let Some((addr, _)) = count {
                            warm_pool_addr(*addr);
                        }
                    }
                    Cmd::Copy { dst, src, .. } => {
                        warm_pool_addr(*dst);
                        warm_pool_addr(*src);
                    }
                    Cmd::Fill { dst, .. } => warm_pool_addr(*dst),
                    Cmd::CopyBufferToTexture { src, .. } => warm_pool_addr(*src),
                    Cmd::CopyTextureToBuffer { dst, .. } => warm_pool_addr(*dst),
                    _ => {}
                }
            }
            if needs_locks {
                let _ = self.host.lock_words();
            }
            self.prepared_held.insert(key, (Rc::downgrade(seg), mem_gen, res_epoch));
            prepared += 1;
        }
        prepared
    }

    /// The backend queue of each title queue made so far.
    pub fn backend_queues(&self) -> impl Iterator<Item = (usize, &B::Queue)> {
        self.queues.iter().map(|(k, q)| (*k, &**q))
    }

    /// Queues whose head has been held longer than `limit`: a line each, with the waits that do
    /// not hold (address, comparison, reference, mask, current value).
    pub fn stuck(&self, limit: std::time::Duration) -> Vec<String> {
        let mut out: Vec<String> = self
            .requested
            .iter()
            .filter_map(|(k, &(want, since))| {
                let f = self.fences.get(k)?;
                let done = self.host.backend.completed(f);
                (done < want && since.elapsed() >= limit)
                    .then(|| format!("fence {k:#x}: signal of {want} requested {:.1?} ago, GPU at {done}", since.elapsed()))
            })
            .collect();
        let memory = self.host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        let fence = |t: usize| wait_fence(&self.host.backend, &self.waiting, &self.unmade, t);
        out.extend(self
            .held
            .holds(&read)
            .into_iter()
            .filter(|h| h.held_for >= limit)
            .map(|h| {
                format!(
                    "queue {:#x}: {} held, head for {:.1?}, {}",
                    h.queue,
                    h.items,
                    h.held_for,
                    hold_text(&h.kind, &read, &fence)
                )
            }));
        out
    }

    /// Gives the host the app's drawable layer (`CAMetalLayer` on Metal, by address): frames the
    /// title presents are shown there from now on.
    pub fn set_surface(&mut self, layer: *mut std::ffi::c_void) -> Result<(), String> {
        self.surface = Some(Rc::new(self.host.backend.create_surface(layer)?));
        Ok(())
    }

    /// `PresentX`: show title textures `keys` after all earlier work on `queue`, including held
    /// work: the first under the others, each later one blended over by its alpha.
    /// `Ok(true)` means accepted (possibly deferred); deferred errors are logged by pump.
    /// `Ok(false)` when there is no surface or the title has none of these textures.
    pub fn present(&mut self, queue: usize, keys: &[usize]) -> Result<bool, String> {
        (self.handles.pause)();
        self.pump();
        if self.surface.is_none() {
            return Ok(false);
        }
        let tex: Vec<_> = keys.iter().filter_map(|&k| self.texture_of(k)).collect();
        if tex.is_empty() {
            return Ok(false);
        }
        let q = self.queue(queue)?;
        if let Some(surface) = &self.surface {
            let n = self.next_action;
            self.next_action += 1;
            self.actions.insert(n, QueuedAction::Present(queue, q, surface.clone(), tex));
            self.lower.borrow_mut().queue_items.entry(queue).or_default().push_back(QueueItem::Action(n));
            self.held.push(queue, Item::Signal(n, 0));
        }
        self.pump();
        Ok(true)
    }

    /// The surface presented to (to read the frame counter, say).
    pub fn surface(&self) -> Option<&B::Surface> {
        self.surface.as_deref()
    }

    /// Whether any queue holds work (a timer should test it again soon).
    pub fn holds(&self) -> bool {
        !self.held.is_empty()
    }

    /// Drains the count of `QueuedAction::Present` completions executed since the last drain.
    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn take_completed_presents(&mut self) -> u32 {
        std::mem::replace(&mut self.completed_presents, 0)
    }

    /// Lets the next pump ask the backend again for what it could not make, without waiting for
    /// [`UNMADE_RETRY`] (`refusal_tests`).
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn retry_unmade_now(&mut self) {
        self.unmade.retry_at = None;
    }

    /// Makes sure title queue `key` has a backend queue before work is held for it.
    pub fn ensure_queue(&mut self, key: usize) -> Result<(), String> {
        self.queue(key).map(|_| ())
    }

    /// Whether `key` is still in `pending` (the exact condition under which `realize(key)` can do work).
    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn has_pending_texture(&self, key: usize) -> bool {
        !self.pending.is_empty() && self.pending.contains_key(&key)
    }

    /// Unloaded or pending textures (smart bake-once fail-closed).
    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn has_unbaked_textures(&self) -> bool {
        !self.unloaded.is_empty() || !self.pending.is_empty()
    }
}

/// The value a wait tests: from the pool via an aligned atomic load when the address lies in a
/// live pool mapping (zero syscalls), else a userspace plain read on macOS, else read from the
/// process's own memory through `safe_read` (which may fault-free fail: the read is checked by
/// the kernel).
fn read_title(memory: &PoolTable, address: u64, bytes: u8) -> Option<u64> {
    let n = usize::from(bytes.min(8));
    if n == 0 {
        return Some(0);
    }
    if let Some(Some(val)) = memory.with_linear_mapping(address, n as u64, |pool, ptr, _| {
        (pool.base != 0).then(|| read_pool_atomic(ptr, n))
    }) {
        return Some(val);
    }
    let mut v = [0u8; 8];
    #[cfg(target_os = "macos")]
    if usize::try_from(address).is_ok_and(|a| memory.read_plain(a, &mut v[..n])) {
        return Some(u64::from_le_bytes(v));
    }
    crate::native::safe_read(address as *const u8, &mut v[..n]).then(|| u64::from_le_bytes(v))
}

/// Reads `n` (1..=8) little-endian bytes from a live pool mapping without a kernel syscall.
/// Uses an aligned `AtomicU64`/`AtomicU32` `Acquire` load for 8- and 4-byte waits, and byte-wise
/// `AtomicU8` `Acquire` loads for unaligned or narrower widths.
fn read_pool_atomic(ptr: *const u8, n: usize) -> u64 {
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
    // SAFETY: `with_linear_mapping` holds `PoolTable::inner` over `PoolInfo::base`, which stays
    // mapped read-write until `let_go_of_pool` after `take_released` under `TITLE`.
    unsafe {
        if n == 8 && (ptr as usize).is_multiple_of(8) {
            return (&*ptr.cast::<AtomicU64>()).load(Ordering::Acquire);
        }
        if n == 4 && (ptr as usize).is_multiple_of(4) {
            return u64::from((&*ptr.cast::<AtomicU32>()).load(Ordering::Acquire));
        }
        let mut v = [0u8; 8];
        for (i, dst) in v.iter_mut().take(n).enumerate() {
            *dst = (&*ptr.add(i).cast::<AtomicU8>()).load(Ordering::Acquire);
        }
        u64::from_le_bytes(v)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod scheduling_tests {
    use super::*;
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_metal::metal::Metal;

    #[test]
    fn signalling_a_fence_releases_all_its_queued_wait_tokens() {
        let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        for _ in 0..1024 {
            title.wait_queue(1, 10, 0, 1);
        }
        title.wait_queue(2, 20, 0, 1);
        title.pump();
        title.pump();
        assert_eq!(title.waiting.len(), 1025);

        title.signal_cpu(10, 0, 1);
        assert!(!title.held.holds_work(1));
        assert!(title.held.holds_work(2));
        assert_eq!(title.waiting.len(), 1);
        title.signal_cpu(20, 0, 1);
        assert!(title.waiting.is_empty());
    }

    #[test]
    fn a_wait_retains_its_fence_across_release_and_address_reuse() {
        let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        title.ensure_queue(1).unwrap();
        let old = title.fence(10, 0).unwrap();
        let weak = Rc::downgrade(&old);
        title.wait_queue(1, 10, 0, 5);
        title.forget_fence(10);
        drop(old);
        assert!(weak.upgrade().is_some(), "queued wait owns the backend fence");
        title.signal_cpu(10, 0, 5); // A new fence at the same title address.
        assert!(title.held.holds_work(1), "the replacement must not satisfy the old wait");
        title.host.backend.signal(&weak.upgrade().unwrap(), 5);
        title.pump();
        assert!(!title.held.holds_work(1));
        assert!(weak.upgrade().is_none(), "completed waits release their retained fences");
    }

    #[test]
    fn a_committed_producer_does_not_put_an_unsatisfied_wait_on_metal() {
        let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        let producer = title.queue(1).unwrap();
        title.ensure_queue(2).unwrap();
        let gate = title.fence(10, 0).unwrap();
        // Deliberately stall a backend producer. A title wait must stay CPU-side even after
        // its signal commits; the same rule applies if this producer subsequently fails.
        title.host.execute(&producer, &[], &[(&gate, 1)], &[]).unwrap();
        title.signal_queue(1, 20, 0, 7);
        title.wait_queue(2, 20, 0, 7);
        assert!(title.held.holds_work(2));
        title.host.backend.signal(&gate, 1);
        let start = std::time::Instant::now();
        while title.held.holds_work(2) {
            assert!(start.elapsed() < std::time::Duration::from_secs(3));
            title.pump();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod timer_cpu_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use baremetal_backend::backend::ComputeBackend;

    #[test]
    fn timer_obligations_survive_holds_and_unsignalled_fences() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        assert!(!t.timer_needed());
        assert!(!t.timer_pump_needed());
        assert!(!t.timer_fence_wait_needed());
        t.signal_queue(1, 2, 0, 3);
        assert!(t.timer_needed(), "submission is not completion");
        assert!(!t.timer_pump_needed(), "unheld signal does not require pump");
        assert!(t.timer_fence_wait_needed(), "signal records a requested fence value");
        assert!(!t.timer_poll_needed(), "a committed signal can wake on completion");
        t.completed();
        assert!(t.timer_needed());
        let f = t.fence(2, 0).unwrap();
        t.host.backend.signal(&f, 3);
        assert_eq!(t.completed(), vec![(2, 3)]);
        assert!(!t.timer_needed());
        assert!(!t.timer_fence_wait_needed());
        t.wait_queue(1, 2, 0, 4);
        assert!(t.timer_needed(), "a fence wait must keep the timer active");
        assert!(t.timer_pump_needed(), "unsatisfied wait holds a queue");
        assert!(!t.timer_poll_needed(), "a made fence wait also wakes on completion");
        t.signal_cpu(2, 0, 4);
        t.completed();
        assert!(!t.timer_needed());
        t.signal_queue(1, 3, 0, 1);
        assert!(t.timer_needed());
        t.forget_fence(3);
        assert!(!t.timer_needed());
    }

    #[test]
    fn completed_with_no_fences_is_empty() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        assert!(t.completed().is_empty(), "empty fences short-circuit completed()");
        assert!(!t.timer_fence_wait_needed());
        assert!(!t.timer_pump_needed());
    }

    #[test]
    fn internal_signal_never_appears_in_completed() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.signal_internal(1, 5).unwrap();
        assert!(t.completed().is_empty(), "internal fence must not enter title fences");
        assert_eq!(t.poll_internal(), 0);
        let f = t.internal_fence.clone().unwrap();
        t.host.backend.signal(&f, 5);
        assert_eq!(t.poll_internal(), 5);
        assert!(t.completed().is_empty(), "completed() must still exclude internal fence");
    }

    #[test]
    fn an_imminent_submit_only_defers_one_timer_pump() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        let fence = t.fence(2, 0).unwrap();
        t.wait_queue(1, 2, 0, 1);
        t.host.backend.signal(&fence, 1);
        assert!(!t.timer_should_pump(true), "give the approaching submit one tick");
        assert_eq!(t.completed(), vec![(2, 1)], "still publish completed fences");
        assert!(t.holds());
        assert!(t.timer_should_pump(true), "the submit may be blocked on TITLE");
        t.pump();
        assert!(!t.holds());
        assert!(!t.timer_should_pump(false), "nothing to pump");

        t.wait_queue(1, 2, 0, 2);
        assert!(!t.timer_should_pump(true));
        t.submit_synced(1, Vec::new());
        assert!(!t.timer_should_pump(true), "the submit pump resets the allowance");
        assert!(t.timer_should_pump(false), "no reason to defer after the submit");
        t.hold_limit = Some(std::time::Duration::ZERO);
        assert!(t.timer_should_pump(true), "keep the explicit hold timeout");
    }

    #[test]
    fn timer_pump_prelock_fence_readiness_skips_only_when_all_heads_pending_and_never_starves() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        let can_skip = |t: &Title<Recording>| {
            let heads = t.held_fence_wait_heads();
            super::super::fence_access::can_skip_timer_pump_with(heads.as_deref(), |f| {
                t.host.backend.completed(f)
            })
        };

        // Empty held queues -> fail-closed (`None`, `can_skip == false`).
        assert!(t.held_fence_wait_heads().is_none());
        assert!(!can_skip(&t));

        // Two queues blocked on pending FenceWaits -> safe to skip TITLE (`can_skip == true`).
        let f1 = t.fence(10, 0).unwrap();
        let f2 = t.fence(11, 0).unwrap();
        t.wait_queue(1, 10, 0, 5);
        t.wait_queue(2, 11, 0, 3);
        assert_eq!(t.held_fence_wait_heads().as_ref().map(Vec::len), Some(2));
        assert!(can_skip(&t), "all-pending FenceWait heads may skip TITLE pre-lock");

        // The instant ONE fence reaches its target, `can_skip` flips to false immediately.
        t.host.backend.signal(&f1, 5);
        assert!(
            !can_skip(&t),
            "ready FenceWait head must never skip TITLE (prevents 976bef946 starvation)"
        );
        t.pump();
        // Queue 1 drained; queue 2 still waits on f2 (0 < 3) -> safe to skip again.
        assert_eq!(t.held_fence_wait_heads().as_ref().map(Vec::len), Some(1));
        assert!(can_skip(&t));

        // Any ValueWait (`Item::Segment` head) forces fail-closed (`None`, `can_skip == false`).
        t.held.push(
            3,
            Item::Segment(
                Rc::new(NativeList::default()),
                vec![ValueWait {
                    address: 0x1000,
                    bytes: 4,
                    comparison: 3,
                    reference: 1,
                    mask: u64::MAX,
                }],
            ),
        );
        assert!(t.held_fence_wait_heads().is_none());
        assert!(!can_skip(&t), "ValueWait head must never skip TITLE");

        // Restore pure FenceWait state on queue 2 by clearing queue 3 via fresh Title.
        let mut t2 = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t2.hold_limit = None;
        let f3 = t2.fence(20, 0).unwrap();
        t2.wait_queue(1, 20, 0, 4);
        assert!(can_skip(&t2));

        // `holds_fills == true` forces fail-closed (`can_skip == false`).
        t2.host.push_test_held_fill(Rc::clone(&f3), 4);
        assert!(t2.host.holds_fills());
        assert!(t2.held_fence_wait_heads().is_none());
        assert!(!can_skip(&t2), "holds_fills must never skip TITLE");

        // Any `Unmade` wait/signal forces fail-closed (`can_skip == false`).
        let mut t3 = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t3.hold_limit = None;
        t3.wait_queue(1, 30, 0, 4);
        assert!(can_skip(&t3));
        t3.host.backend.refuse_fences.set(true);
        t3.wait_queue(2, 31, 0, 2);
        assert!(t3.held_fence_wait_heads().is_none());
        assert!(!can_skip(&t3), "Unmade wait must never skip TITLE");
        let _ = f2;
    }

    /// A queue wait for a fence nothing signals holds its queue until `hold_limit`, then goes
    /// on (#10), counted; with no limit it stays held.
    #[test]
    fn a_wait_nothing_satisfies_is_broken_after_the_limit() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.wait_queue(1, 2, 0, 5);
        for _ in 0..3 {
            t.pump();
        }
        assert!(t.holds(), "no limit: held for good");
        assert_eq!(t.stats.broken, 0);
        let line = &t.stuck(std::time::Duration::ZERO)[0];
        assert!(line.starts_with("queue 0x1: 1 held, head for ") && line.ends_with(", fence 0x2 wait for 5, GPU at 0"), "{line}");
        t.hold_limit = Some(std::time::Duration::ZERO);
        t.pump();
        assert!(!t.holds(), "the wait was broken");
        assert_eq!(t.stats.broken, 1);
        assert!(t.waiting.is_empty(), "the broken wait's fence is let go");
    }

    /// A queue Signal whose fence or queue the backend could not make is held at its queue's
    /// head, work behind it waits, and it is made at a later pump, then signalled; it was dropped
    /// unlogged (#486).
    #[test]
    fn a_signal_whose_fence_or_queue_was_not_made_is_kept_until_it_can_be() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        // Copy-back (on by default) gives each queue's work a signal of its own; this counts the title's.
        t.set_texture_back(false);
        t.host.backend.refuse_fences.set(true);
        t.signal_queue(1, 2, 0, 3);
        t.held
            .push(1, Item::Segment(Rc::new(NativeList::default()), Vec::new()));
        t.pump();
        assert!(t.holds(), "the Signal is held for retry, not dropped");
        assert_eq!(t.stats.pieces, 0, "the work behind it waits");
        assert!(t.host.backend.signalled.borrow().is_empty());
        t.host.backend.refuse_fences.set(false);
        let later = std::time::Instant::now() + std::time::Duration::from_secs(3600);
        t.unmade.retry_at = Some(later);
        t.pump();
        assert!(t.holds(), "not asked again before `retry_at`");
        t.unmade.retry_at = None;
        t.pump();
        assert!(!t.holds());
        assert_eq!(t.stats.pieces, 1);
        assert_eq!(*t.host.backend.signalled.borrow(), [3]);

        t.host.backend.refuse_queues.set(true);
        t.signal_queue(4, 2, 0, 5);
        t.pump();
        assert!(t.holds(), "no queue: held as well");
        t.host.backend.refuse_queues.set(false);
        t.unmade.retry_at = None;
        t.pump();
        assert!(!t.holds());
        assert_eq!(*t.host.backend.signalled.borrow(), [3, 5]);
    }

    /// A queue Wait whose fence could not be made holds its queue until the fence is made and
    /// reaches the value; it was dropped unlogged and the queue ran ahead (#486).
    #[test]
    fn a_wait_whose_fence_was_not_made_holds_its_queue_until_signalled() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(1, 2, 0, 5);
        assert!(t.holds(), "the Wait is held, not dropped");
        let line = &t.stuck(std::time::Duration::ZERO)[0];
        assert!(
            line.ends_with("fence 0x2 wait for 5, GPU at 0 (fence not made yet)"),
            "{line}"
        );
        t.host.backend.refuse_fences.set(false);
        t.unmade.retry_at = None;
        t.pump();
        assert!(t.unmade.waits.is_empty() && t.holds(), "made, at 0");
        t.signal_cpu(2, 0, 5);
        assert!(!t.holds(), "signalled, released");
        assert!(t.waiting.is_empty());
    }

    /// A Signal and a Wait whose fence was not made stay paired when the title releases it: a new
    /// fence at the same address releases neither, and the old Signal, made later, releases the
    /// old Wait (as the made path's `Rc` of the fence does) (#486).
    #[test]
    fn an_unmade_signal_and_wait_stay_paired_when_their_fence_is_released() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.complete_on_submit.set(true);
        t.ensure_queue(2).unwrap();
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(1, 10, 0, 5);
        t.signal_queue(2, 10, 0, 7);
        t.forget_fence(10);
        t.host.backend.refuse_fences.set(false);
        let later = std::time::Instant::now() + std::time::Duration::from_secs(3600);
        t.unmade.retry_at = Some(later);
        t.signal_cpu(10, 0, 5); // A new fence at the same title address.
        assert!(
            t.held.holds_work(1),
            "the new fence must not release the old wait"
        );
        assert!(t.host.backend.signalled.borrow().is_empty());
        let lines = t.stuck(std::time::Duration::ZERO);
        let note = "(fence released before it was made)";
        assert!(lines.iter().any(|l| l.ends_with(note)), "{lines:?}");
        t.unmade.retry_at = None;
        t.pump();
        assert!(
            !t.held.holds_work(1) && !t.held.holds_work(2),
            "the old fence's own Signal releases the old Wait"
        );
        assert_eq!(*t.host.backend.signalled.borrow(), [7]);
        assert_eq!(t.fence_value(10, 0), 5, "the new fence is not signalled");
        assert!(t.ghosts.is_empty(), "the ghost's fence is let go");
    }

    /// A Signal held only for its queue, whose fence was made and then released by the title,
    /// still signals that fence once its queue is made, releasing a Wait on it (#486).
    #[test]
    fn a_signal_held_for_its_queue_still_signals_its_released_fence() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.complete_on_submit.set(true);
        t.ensure_queue(2).unwrap();
        t.host.backend.refuse_queues.set(true);
        t.signal_queue(1, 10, 0, 7);
        t.wait_queue(2, 10, 0, 7);
        t.forget_fence(10);
        assert!(t.held.holds_work(2));
        t.host.backend.refuse_queues.set(false);
        t.unmade.retry_at = None;
        t.pump();
        assert_eq!(*t.host.backend.signalled.borrow(), [7]);
        assert!(!t.held.holds_work(1) && !t.held.holds_work(2));
    }

    /// A fence made after a Wait was held for it (by `fence_value`, which does not pump) and
    /// then released keeps its Wait: the Wait is bound to it, not left at its initial value.
    #[test]
    fn a_fence_made_before_its_release_keeps_its_waits() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(1, 10, 0, 5);
        t.signal_cpu(10, 0, 3);
        t.host.backend.refuse_fences.set(false);
        assert_eq!(t.fence_value(10, 0), 3, "made at the CPU Signal's value");
        t.forget_fence(10);
        let line = &t.stuck(std::time::Duration::ZERO)[0];
        assert!(line.ends_with("fence 0xa wait for 5, GPU at 3"), "{line}");
    }

    /// A CPU Signal kept for a fence not made yet goes with the fence when the title releases
    /// it: a new fence at the same address starts at its own value (#486).
    #[test]
    fn a_kept_cpu_signal_does_not_outlive_its_fence() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.host.backend.refuse_fences.set(true);
        t.signal_cpu(10, 0, 5);
        t.forget_fence(10);
        t.host.backend.refuse_fences.set(false);
        assert_eq!(t.fence_value(10, 0), 0, "the new fence has had no Signal");
    }

    /// A ghost's kept CPU value is let go with its last Wait, even if its fence is never made.
    #[test]
    fn a_ghosts_kept_value_is_let_go_with_its_waits() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(1, 10, 0, 5);
        t.signal_cpu(10, 0, 3);
        t.forget_fence(10);
        assert!(t.unmade.has_ghost_value());
        t.hold_limit = Some(std::time::Duration::ZERO);
        t.pump(); // Breaks the Wait: nothing refers to the ghost now.
        assert!(!t.held.holds_work(1));
        t.hold_limit = None;
        t.wait_queue(2, 11, 0, 1); // Held work, so the next pump runs.
        assert!(!t.unmade.has_ghost_value(), "{:?}", t.unmade.cpu);
    }

    /// A new failure does not put off the retry of an older one that is due: the title fails
    /// often while the backend cannot make its objects, and each failure moving `retry_at` on
    /// would keep an older Signal from ever being retried (#486). A queue Signal and a queue Wait
    /// each fail after an older Signal's retry is due; the pump they run still retries it.
    #[test]
    fn a_new_failure_does_not_put_off_a_due_retry() {
        // The second failure is a queue Signal's: its queue cannot be made.
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.ensure_queue(1).unwrap();
        t.host.backend.refuse_fences.set(true);
        t.signal_queue(1, 10, 0, 3);
        t.host.backend.refuse_fences.set(false);
        t.unmade.retry_at = Some(std::time::Instant::now()); // Due.
        t.host.backend.refuse_queues.set(true);
        t.signal_queue(2, 11, 0, 5);
        assert_eq!(
            *t.host.backend.signalled.borrow(),
            [3],
            "the due retry of the older Signal was put off"
        );
        assert!(t.held.holds_work(2), "the new Signal waits for its queue");

        // The second failure is a queue Wait's: its fence cannot be made.
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.refuse_queues.set(true);
        t.signal_queue(1, 10, 0, 7);
        t.host.backend.refuse_queues.set(false);
        t.unmade.retry_at = Some(std::time::Instant::now()); // Due.
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(2, 11, 0, 1);
        assert_eq!(
            *t.host.backend.signalled.borrow(),
            [7],
            "the due retry of the older Signal was put off"
        );
        assert!(t.held.holds_work(2), "the new Wait holds its queue");
    }

    /// A CPU Signal of a fence not made yet is kept: the title reads it back, a held Wait for it
    /// goes on, and the fence is made at that value (#486).
    #[test]
    fn a_cpu_signal_of_an_unmade_fence_is_kept() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.hold_limit = None;
        t.host.backend.refuse_fences.set(true);
        t.signal_cpu(10, 0, 5);
        assert_eq!(
            t.fence_value(10, 0),
            5,
            "the title's own Signal is not undone"
        );
        t.wait_queue(1, 11, 0, 3);
        assert!(t.held.holds_work(1));
        t.signal_cpu(11, 0, 3);
        assert!(!t.held.holds_work(1), "released by the CPU Signal");
        t.host.backend.refuse_fences.set(false);
        assert_eq!(t.fence_value(10, 0), 5, "made at the value signalled");
    }

    #[test]
    fn the_hold_limit_is_off_unless_set() {
        assert_eq!(parse_hold_limit(None), None);
        assert_eq!(parse_hold_limit(Some("0")), None);
        assert_eq!(parse_hold_limit(Some("soon")), None);
        assert_eq!(parse_hold_limit(Some(" 45 ")), Some(std::time::Duration::from_secs(45)));
    }

    #[test]
    fn pool_read_title_uses_atomic_load_for_aligned_and_unaligned_pool_waits() {
        use crate::native::memory::{PoolInfo, PoolObserver};
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

        #[repr(align(16))]
        struct AlignedPool([u8; 64]);

        let backing = Box::new(AlignedPool([0u8; 64]));
        let base = backing.0.as_ptr() as usize;
        let va: usize = 0x2000_0000;
        let memory = PoolTable::default();
        let info = PoolInfo { id: 7, base, len: backing.0.len(), memory_entry: None };
        memory.pool_created(&info);
        memory.mapped(va, backing.0.len(), &info, 0);

        // Aligned 8-byte atomic store -> 8-byte pool read.
        unsafe { (&*(base as *const AtomicU64)).store(0x0123_4567_89AB_CDEF, Ordering::Release) };
        assert_eq!(read_title(&memory, va as u64, 8), Some(0x0123_4567_89AB_CDEF));
        assert_eq!(read_title(&memory, va as u64, 4), Some(0x89AB_CDEF));

        // Aligned 4-byte atomic store at +8 -> 4-byte pool read.
        unsafe { (&*((base + 8) as *const AtomicU32)).store(0xCAFE_BABE, Ordering::Release) };
        assert_eq!(read_title(&memory, (va + 8) as u64, 4), Some(0xCAFE_BABE));

        // Unaligned offset (+2, 4 bytes) falls back cleanly to byte-wise atomic loads.
        assert_eq!(read_title(&memory, (va + 2) as u64, 4), Some(0x4567_89AB));
        // Zero-width wait returns Some(0).
        assert_eq!(read_title(&memory, va as u64, 0), Some(0));

        drop(backing);
    }

    #[test]
    fn read_title_falls_back_to_safe_read_outside_pools() {
        use crate::native::memory::{PoolInfo, PoolObserver};

        let memory = PoolTable::default();
        let word: u64 = 0xDEAD_BEEF_1234_5678;
        let addr = (&word as *const u64) as u64;
        assert_eq!(read_title(&memory, addr, 8), Some(word));
        assert_eq!(read_title(&memory, addr, 4), Some(0x1234_5678));
        // Null/unmapped address must fail cleanly without faulting.
        assert_eq!(read_title(&memory, 0, 8), None);
        assert_eq!(read_title(&memory, 0x1000, 4), None);

        // A pool without its own host mapping (`base == 0`) must not dereference `0 + offset`,
        // falling through to `safe_read` instead.
        let null_pool = PoolInfo { id: 99, base: 0, len: 4096, memory_entry: None };
        memory.pool_created(&null_pool);
        memory.mapped(addr as usize, 64, &null_pool, 0);
        assert_eq!(read_title(&memory, addr, 8), Some(word));
        memory.mapped(0x1000, 64, &null_pool, 0);
        assert_eq!(read_title(&memory, 0x1000, 4), None);
    }

    /// Mapped readable pool returns the exact little-endian value (atomic / plain-read fast
    /// path); an unmapped address returns `None` without faulting.
    #[test]
    fn read_title_plain_read_returns_le_value_and_none_unmapped() {
        use crate::native::memory::{PoolInfo, PoolObserver};

        #[repr(align(16))]
        struct AlignedPool([u8; 64]);

        let mut backing = Box::new(AlignedPool([0u8; 64]));
        let base = backing.0.as_ptr() as usize;
        let va: usize = 0x3000_0000;
        let memory = PoolTable::default();
        let info = PoolInfo { id: 8, base, len: backing.0.len(), memory_entry: None };
        memory.pool_created(&info);
        memory.mapped(va, backing.0.len(), &info, 0);

        let want: u64 = 0xFEDC_BA98_7654_3210;
        backing.0[..8].copy_from_slice(&want.to_le_bytes());
        assert_eq!(read_title(&memory, va as u64, 8), Some(want));
        assert_eq!(read_title(&memory, va as u64, 4), Some(0x7654_3210));
        assert_eq!(read_title(&memory, va as u64, 2), Some(0x3210));
        assert_eq!(read_title(&memory, va as u64, 1), Some(0x10));

        assert_eq!(read_title(&memory, 0, 8), None);
        assert_eq!(read_title(&memory, 0x1000, 4), None);

        drop(backing);
    }

    #[test]
    fn held_segment_prep_ahead_warms_tables_and_preserves_strict_fifo() {
        use crate::native::list::{Cmd, ComputePso, Root};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use baremetal_backend::resources::HeapKind;
        use std::sync::atomic::{AtomicU64, Ordering};

        #[repr(align(16))]
        struct AlignedPool([u8; 4096]);

        let backing = Box::new(AlignedPool([0u8; 4096]));
        let base = backing.0.as_ptr() as usize;
        let va: usize = 0x4000_0000;
        let memory = Arc::new(PoolTable::default());
        let info = PoolInfo { id: 11, base, len: backing.0.len(), memory_entry: None };
        memory.pool_created(&info);
        memory.mapped(va, backing.0.len(), &info, 0);

        let mut t = Title::new(Recording::default(), memory.clone());
        t.set_texture_back(false);
        t.hold_limit = None;

        let heap = t.host.heap(HeapKind::Resource, 0x5000_0000, 1024).unwrap();
        assert!(heap.table.borrow().is_none(), "page table not built yet");
        assert_eq!(heap.pairs.get().1, 0, "pairs not written yet");

        let pso = Rc::new(ComputePso {
            pso: (),
            binding: None,
            threads: [64, 1, 1],
        });
        let mut consumer_list = NativeList::default();
        consumer_list.cmds.push(Cmd::Dispatch {
            pso,
            root: vec![Some(Root::Table(heap.clone(), 0)), Some(Root::View(va as u64))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        });
        let mut second_list = NativeList::default();
        second_list.fill((va + 64) as u64, 4, 0xAB);

        // Hold queue 2 behind an unsatisfied fence wait, followed by two segments (the second
        // also gated on a pool ValueWait).
        t.wait_queue(2, 10, 0, 1);
        let value_wait = Wait {
            address: (va + 16) as u64,
            bytes: 8,
            comparison: 7, // GREATER_EQUAL
            reference: 42,
            mask: u64::MAX,
        };
        t.submit_synced(2, vec![(consumer_list, vec![]), (second_list, vec![value_wait])]);

        assert!(t.held.holds_work(2), "queue 2 must stay held behind unsatisfied fence");
        assert_eq!(t.stats.pieces, 0, "no piece submitted ahead of fence wait");
        assert!(heap.table.borrow().is_some(), "prep-ahead built resource heap page table while held");
        assert!(heap.pairs.get().1 > 0, "prep-ahead wrote pool pairs while held");
        assert_eq!(t.prepared_held.len(), 2, "both held segments cached as prepared");
        assert_eq!(t.prepare_held_segments(), 0, "unchanged held segments are not re-prepared");

        // Satisfying only the pool ValueWait must NOT bypass the earlier FenceWait (strict FIFO).
        unsafe { (&*((base + 16) as *const AtomicU64)).store(42, Ordering::Release) };
        t.pump();
        assert!(t.held.holds_work(2), "ValueWait satisfaction must not overtake FenceWait");
        assert_eq!(t.stats.pieces, 0);

        // Now satisfy the fence: both segments release in strict FIFO order and clear prepared_held.
        t.signal_cpu(10, 0, 1);
        assert!(!t.held.holds_work(2));
        assert_eq!(t.stats.pieces, 1);
        assert!(t.prepared_held.is_empty(), "prepared_held cleared once held queues drain");

        drop(backing);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod gpu_wait_lowering_tests {
    use super::*;
    use crate::native::host::DescriptorBackend;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
    use baremetal_backend::resources::{
        Format, GraphicsBackend, HeapKind, PassSubmission, PresentBackend, RenderPipelineDesc,
        ResourceBackend, SamplerDesc, SubmitFailure, TextureDesc, ViewDesc,
    };
    use std::cell::{Cell, RefCell};

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedSubmit {
        queue: usize,
        waits: Vec<(usize, u64)>,
        signals: Vec<(usize, u64)>,
        passes: usize,
    }

    #[derive(Default)]
    struct EventWaitBackend {
        error_safe: Cell<bool>,
        refuse_fences: Cell<bool>,
        next_queue: Cell<usize>,
        next_fence: Cell<usize>,
        in_flight: RefCell<HashMap<usize, u64>>,
        progress: RefCell<HashMap<usize, (u64, u64)>>,
        submits: RefCell<Vec<RecordedSubmit>>,
    }

    impl EventWaitBackend {
        fn new(error_safe: bool) -> Self {
            Self {
                error_safe: Cell::new(error_safe),
                ..Self::default()
            }
        }

        fn set_in_flight(&self, q: usize, n: u64) {
            self.in_flight.borrow_mut().insert(q, n);
        }

        fn set_progress(&self, q: usize, committed: u64, completed: u64) {
            self.progress.borrow_mut().insert(q, (committed, completed));
        }

        fn take_submits(&self) -> Vec<RecordedSubmit> {
            std::mem::take(&mut *self.submits.borrow_mut())
        }
    }

    impl DescriptorBackend for EventWaitBackend {
        type Descriptor = ();
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            crate::native::host::DirectHeapWriter::new(self, heap)
        }
        fn capture_descriptor(&self, _: &(), _: usize) {}
        fn write_descriptor(&self, _: &(), _: usize, _: &()) {}
    }

    impl ComputeBackend for EventWaitBackend {
        type Queue = usize;
        type Fence = (usize, Cell<u64>);
        type Buffer = ();
        type Pipeline = ();
        type Heap = ();

        fn create_queue(&self) -> Result<usize, String> {
            let id = self.next_queue.get() + 1;
            self.next_queue.set(id);
            Ok(id)
        }
        fn create_fence(&self, initial: u64) -> Result<(usize, Cell<u64>), String> {
            if self.refuse_fences.get() {
                return Err("no fence for test".into());
            }
            let id = self.next_fence.get() + 1;
            self.next_fence.set(id);
            Ok((id, Cell::new(initial)))
        }
        fn wrap_title_memory(&self, _: *mut u8, _: usize) -> Result<(), String> {
            Ok(())
        }
        fn host_buffer(&self, len: usize) -> Result<((), *mut u8), String> {
            let mem = Box::leak(vec![0u8; len.max(1)].into_boxed_slice());
            Ok(((), mem.as_mut_ptr()))
        }
        fn gpu_address(&self, _: &(), p: *const u8) -> u64 {
            p as u64
        }
        fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> {
            Ok(())
        }
        fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> {
            Ok(())
        }
        fn submit(&self, _: &usize, _: &Submission<'_, Self>) -> Result<(), String> {
            unreachable!()
        }
        fn signal(&self, f: &(usize, Cell<u64>), v: u64) {
            f.1.set(v);
        }
        fn completed(&self, f: &(usize, Cell<u64>)) -> u64 {
            f.1.get()
        }
        fn wait(&self, f: &(usize, Cell<u64>), v: u64, _: u64) -> bool {
            f.1.get() >= v
        }
        fn queue_in_flight(&self, q: &usize) -> u64 {
            self.in_flight.borrow().get(q).copied().unwrap_or(0)
        }
        fn queue_commit_progress(&self, q: &usize) -> Option<(u64, u64)> {
            self.progress.borrow().get(q).copied()
        }
        fn supports_error_safe_event_wait(&self) -> bool {
            self.error_safe.get()
        }
    }

    impl ResourceBackend for EventWaitBackend {
        type Texture = usize;
        type Sampler = ();
        fn create_heap(&self, _: HeapKind, _: usize) -> Result<(), String> { Ok(()) }
        fn heap_address(&self, _: &(), _: usize) -> u64 { 0 }
        fn write_buffer(&self, _: &(), _: usize, _: &(), _: *const u8, _: u32) {}
        fn write_texture(&self, _: &(), _: usize, _: &usize, _: f32) {}
        fn write_sampler(&self, _: &(), _: usize, _: &(), _: f32) {}
        fn clear_entry(&self, _: &(), _: usize) {}
        fn create_texture(&self, _: &TextureDesc) -> Result<usize, String> { Ok(1) }
        fn create_texture_view(&self, t: &usize, _: &ViewDesc) -> Result<usize, String> { Ok(*t) }
        fn create_texture_over_memory(&self, _: &(), _: *const u8, _: &TextureDesc, _: usize) -> Result<usize, String> { Ok(1) }
        fn linear_alignment(&self, _: Format) -> usize { 256 }
        fn upload_texture(&self, _: &usize, _: usize, _: usize, _: &[u8], _: usize, _: usize) {}
        fn read_texture(&self, _: &usize, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {}
        fn create_sampler(&self, _: &SamplerDesc) -> Result<(), String> { Ok(()) }
    }

    impl GraphicsBackend for EventWaitBackend {
        type RenderPipeline = ();
        fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> { Ok(()) }
        fn submit_passes(&self, q: &usize, work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
            self.submits.borrow_mut().push(RecordedSubmit {
                queue: *q,
                waits: work.waits.iter().map(|(f, v)| (f.0, *v)).collect(),
                signals: work.signals.iter().map(|(f, v)| (f.0, *v)).collect(),
                passes: work.passes.len(),
            });
            Ok(())
        }
    }

    impl PresentBackend for EventWaitBackend {
        type Surface = ();
        fn create_surface(&self, _: *mut std::ffi::c_void) -> Result<(), String> { Ok(()) }
        fn present(&self, _: &usize, _: &(), _: &[&usize]) -> Result<(), String> { Ok(()) }
    }

    #[repr(align(16))]
    struct AlignedPool([u8; 4096]);

    fn test_pool(id: usize, va: usize) -> (Box<AlignedPool>, Arc<PoolTable>) {
        let backing = Box::new(AlignedPool([0u8; 4096]));
        let base = backing.0.as_ptr() as usize;
        let memory = Arc::new(PoolTable::default());
        let info = PoolInfo { id, base, len: backing.0.len(), memory_entry: None };
        memory.pool_created(&info);
        memory.mapped(va, backing.0.len(), &info, 0);
        (backing, memory)
    }

    fn fill_list(va: u64, byte: u8) -> NativeList<EventWaitBackend> {
        let mut l = NativeList::default();
        l.fill(va, 4, byte);
        l
    }

    #[test]
    fn bounded_committed_fence_wait_lowers_to_gpu_event_wait() {
        let va: usize = 0x5000_0000;
        let (_backing, memory) = test_pool(301, va);
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let f20 = t.fence(20, 0).unwrap();
        let f20_id = f20.0;

        // Producer commits signal(20, 7) with bounded backlog (in_flight == 2 <= 2).
        t.host.backend.set_in_flight(q1, 2);
        t.signal_queue(1, 20, 0, 7);
        let prod_submits = t.host.backend.take_submits();
        assert_eq!(prod_submits.len(), 1);
        assert_eq!(prod_submits[0].signals, vec![(f20_id, 7)]);

        // Standalone wait_queue without consumer work stays held (no empty wait-only CB).
        t.wait_queue(2, 20, 0, 7);
        assert!(t.held.holds_work(2), "standalone FenceWait must not emit an empty CB");
        assert!(t.host.backend.take_submits().is_empty());

        // Submitting consumer work behind the wait lowers it immediately to GPU encodeWaitForEvent.
        t.submit_synced(2, vec![(fill_list(va as u64, 0x11), vec![])]);
        assert!(!t.held.holds_work(2), "bounded committed FenceWait must lower to GPU");
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].queue, q2);
        assert_eq!(subs[0].waits, vec![(f20_id, 7)]);

        // Ordering check: [seg1, FenceWait(21, 3), seg2] on queue 2 must execute seg1 WITHOUT
        // waiting on fence 21, and seg2 WITH waits=[(f21, 3)].
        let f21 = t.fence(21, 0).unwrap();
        let f21_id = f21.0;
        t.host.backend.set_in_flight(q1, 1);
        t.signal_queue(1, 21, 0, 3);
        let _ = t.host.backend.take_submits();

        // Hold queue 2 momentarily behind an unsatisfied fence 99 so seg1, FenceWait(21,3), seg2
        // all sit in queue 2 before releasing fence 99.
        t.wait_queue(2, 99, 0, 1);
        t.submit_synced(2, vec![(fill_list((va + 16) as u64, 0x22), vec![])]);
        t.wait_queue(2, 21, 0, 3);
        t.submit_synced(2, vec![(fill_list((va + 32) as u64, 0x33), vec![])]);
        assert!(t.held.holds_work(2));
        assert!(t.host.backend.take_submits().is_empty());

        t.signal_cpu(99, 0, 1);
        assert!(!t.held.holds_work(2));
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 2, "seg1 must flush before FenceWait(21,3) lowers for seg2");
        assert_eq!(subs[0].waits, vec![], "seg1 must not wait for a later FenceWait");
        assert_eq!(subs[1].waits, vec![(f21_id, 3)], "seg2 carries lowered GPU wait");
    }

    #[test]
    fn matched_committed_bottom_of_pipe_value_wait_lowers_to_gpu_event_wait() {
        let va: usize = 0x5100_0000;
        let (_backing, memory) = test_pool(302, va);
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let q3 = *t.queue(3).unwrap();
        t.host.backend.set_in_flight(q1, 1);

        // 1. Producer commits a 32-bit bottom-of-pipe write (flag32 = 1).
        let flag32 = (va + 64) as u64;
        let mut prod = NativeList::default();
        prod.fill(va as u64, 16, 0xAA);
        prod.write_value(flag32, 1, 4);
        t.submit_synced(1, vec![(prod, vec![])]);
        let prod_subs = t.host.backend.take_submits();
        assert_eq!(prod_subs.len(), 1);
        assert_eq!(prod_subs[0].signals.len(), 1, "producer CB must carry internal value_fence signal");
        let (vf_id, vf_seq1) = prod_subs[0].signals[0];
        assert!(t.completed().is_empty(), "internal value_fence must never appear in completed()");

        // Two consumer queues both wait on flag32 == 1: both lower to GPU wait (vf_id, vf_seq1).
        let wait32 = Wait { address: flag32, bytes: 4, comparison: 3, reference: 1, mask: u32::MAX as u64 };
        t.submit_synced(2, vec![(fill_list((va + 128) as u64, 0x10), vec![wait32])]);
        t.submit_synced(3, vec![(fill_list((va + 192) as u64, 0x20), vec![wait32])]);
        assert!(!t.held.holds_work(2));
        assert!(!t.held.holds_work(3));
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 2);
        assert_eq!((subs[0].queue, &subs[0].waits), (q2, &vec![(vf_id, vf_seq1)]));
        assert_eq!((subs[1].queue, &subs[1].waits), (q3, &vec![(vf_id, vf_seq1)]));

        // 2. 64-bit bottom-of-pipe write + multi-segment list [seg_pre (no wait), seg_post (wait64)]:
        // seg_pre runs with waits=[], seg_post runs with waits=[(vf_id, vf_seq2)].
        let flag64 = (va + 256) as u64;
        let target64 = 0x1122_3344_5566_7788u64;
        let mut prod64 = NativeList::default();
        prod64.write_value(flag64, target64, 8);
        t.submit_synced(1, vec![(prod64, vec![])]);
        let prod64_subs = t.host.backend.take_submits();
        assert_eq!(prod64_subs.len(), 1);
        let (vf_id2, vf_seq2) = prod64_subs[0].signals[0];
        assert_eq!(vf_id2, vf_id);
        assert_eq!(vf_seq2, vf_seq1 + 1);

        let wait64 = Wait { address: flag64, bytes: 8, comparison: 7, reference: target64, mask: u64::MAX };
        t.submit_synced(
            2,
            vec![
                (fill_list((va + 320) as u64, 0x30), vec![]),
                (fill_list((va + 384) as u64, 0x40), vec![wait64]),
            ],
        );
        assert!(!t.held.holds_work(2));
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 2, "seg_pre and seg_post must split so seg_pre never waits on seg_post");
        assert_eq!(subs[0].waits, vec![]);
        assert_eq!(subs[1].waits, vec![(vf_id, vf_seq2)]);
    }

    #[test]
    fn unsafe_unbounded_uncommitted_or_ambiguous_waits_stay_cpu_held() {
        use std::sync::atomic::{AtomicU32, Ordering};

        let va: usize = 0x5200_0000;
        let (backing, memory) = test_pool(303, va);
        let base = backing.0.as_ptr() as usize;

        // (a) Backend without error-safe event wait (`supports_error_safe_event_wait() == false`)
        // MUST keep committed fence waits and value waits on the CPU-held path.
        {
            let mut t = Title::new(EventWaitBackend::new(false), memory.clone());
            t.set_texture_back(false);
            let q1 = *t.queue(1).unwrap();
            t.host.backend.set_in_flight(q1, 1);
            t.signal_queue(1, 20, 0, 5);
            let _ = t.host.backend.take_submits();
            t.wait_queue(2, 20, 0, 5);
            t.submit_synced(2, vec![(fill_list(va as u64, 1), vec![])]);
            assert!(t.held.holds_work(2), "must stay CPU-held when supports_error_safe_event_wait() == false");
            assert!(t.host.backend.take_submits().is_empty());
        }

        // (b) High backlog (`queue_in_flight > MAX_GPU_WAIT_IN_FLIGHT`) MUST stay CPU-held until backlog drops <= cap.
        {
            let mut t = Title::new(EventWaitBackend::new(true), memory.clone());
            t.set_texture_back(false);
            let q1 = *t.queue(1).unwrap();
            t.host.backend.set_in_flight(q1, MAX_GPU_WAIT_IN_FLIGHT + 1);
            t.signal_queue(1, 20, 0, 5);
            let _ = t.host.backend.take_submits();
            t.wait_queue(2, 20, 0, 5);
            t.submit_synced(2, vec![(fill_list(va as u64, 2), vec![])]);
            assert!(t.held.holds_work(2), "backlog > MAX_GPU_WAIT_IN_FLIGHT must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // Once backlog drops to cap, pump() lowers cleanly to GPU.
            t.host.backend.set_in_flight(q1, MAX_GPU_WAIT_IN_FLIGHT);
            t.pump();
            assert!(!t.held.holds_work(2), "backlog == MAX_GPU_WAIT_IN_FLIGHT lowers cleanly");
            assert_eq!(t.host.backend.take_submits().len(), 1);
        }

        // (c) Uncommitted producer (held behind an unmet wait on queue 1) MUST stay CPU-held.
        {
            let mut t = Title::new(EventWaitBackend::new(true), memory.clone());
            t.set_texture_back(false);
            let q1 = *t.queue(1).unwrap();
            t.host.backend.set_in_flight(q1, 0);
            t.wait_queue(1, 99, 0, 1); // blocks queue 1
            t.signal_queue(1, 20, 0, 5); // NOT committed yet!
            t.wait_queue(2, 20, 0, 5);
            t.submit_synced(2, vec![(fill_list(va as u64, 3), vec![])]);
            assert!(t.held.holds_work(1));
            assert!(t.held.holds_work(2), "uncommitted producer must keep consumer CPU-held");
            assert!(t.host.backend.take_submits().is_empty());
        }

        // (d) Fence rewind invalidates earlier committed GPU signal.
        {
            let mut t = Title::new(EventWaitBackend::new(true), memory.clone());
            t.set_texture_back(false);
            let q1 = *t.queue(1).unwrap();
            t.host.backend.set_in_flight(q1, 1);
            t.signal_queue(1, 20, 0, 5);
            t.signal_cpu(20, 0, 0); // rewind!
            let _ = t.host.backend.take_submits();
            t.wait_queue(2, 20, 0, 5);
            t.submit_synced(2, vec![(fill_list(va as u64, 4), vec![])]);
            assert!(t.held.holds_work(2), "CPU rewind must invalidate committed GPU signal");
            assert!(t.host.backend.take_submits().is_empty());
        }

        // (e) Ambiguous value-waits: CPU write after commit, two in-flight GPU writers,
        // uncommitted held writer, and completed-yet-unmatched memory all stay CPU-held.
        {
            let mut t = Title::new(EventWaitBackend::new(true), memory.clone());
            t.set_texture_back(false);
            let q1 = *t.queue(1).unwrap();
            t.host.backend.set_in_flight(q1, 1);

            // e1: CPU modifies the address after producer commits -> ambiguous CPU write!
            let flag_cpu = (va + 64) as u64;
            let mut prod = NativeList::default();
            prod.write_value(flag_cpu, 7, 4);
            t.submit_synced(1, vec![(prod, vec![])]);
            let _ = t.host.backend.take_submits();
            // CPU writes 3 (neither 0 nor 7) to flag_cpu!
            unsafe { (&*((base + 64) as *const AtomicU32)).store(3, Ordering::Release) };
            let wait_cpu = Wait { address: flag_cpu, bytes: 4, comparison: 3, reference: 7, mask: u32::MAX as u64 };
            t.submit_synced(2, vec![(fill_list((va + 128) as u64, 5), vec![wait_cpu])]);
            assert!(t.held.holds_work(2), "CPU write after commit must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // e2: Two concurrent in-flight GPU writers to the same address -> ambiguous!
            let flag_two = (va + 192) as u64;
            let mut p_a = NativeList::default();
            p_a.write_value(flag_two, 1, 4);
            let mut p_b = NativeList::default();
            p_b.write_value(flag_two, 2, 4);
            t.submit_synced(1, vec![(p_a, vec![])]);
            t.submit_synced(1, vec![(p_b, vec![])]);
            let _ = t.host.backend.take_submits();
            let wait_two = Wait { address: flag_two, bytes: 4, comparison: 3, reference: 2, mask: u32::MAX as u64 };
            t.submit_synced(3, vec![(fill_list((va + 256) as u64, 6), vec![wait_two])]);
            assert!(t.held.holds_work(3), "multiple in-flight GPU writers must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // e3: Uncommitted held segment also writing the address -> ambiguous!
            let flag_held = (va + 320) as u64;
            let mut p_ok = NativeList::default();
            p_ok.write_value(flag_held, 1, 4);
            t.submit_synced(1, vec![(p_ok, vec![])]);
            let _ = t.host.backend.take_submits();
            // Queue 4 holds an uncommitted writer to flag_held.
            t.wait_queue(4, 77, 0, 1);
            let mut p_held = NativeList::default();
            p_held.write_value(flag_held, 9, 4);
            t.submit_synced(4, vec![(p_held, vec![])]);
            let wait_held = Wait { address: flag_held, bytes: 4, comparison: 3, reference: 1, mask: u32::MAX as u64 };
            t.submit_synced(5, vec![(fill_list((va + 384) as u64, 7), vec![wait_held])]);
            assert!(t.held.holds_work(5), "uncommitted held writer to same address must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // e4: Wrong width (8-byte wait vs 4-byte write) or non-matching value -> CPU-held!
            let flag_mismatch = (va + 448) as u64;
            let mut p_m = NativeList::default();
            p_m.write_value(flag_mismatch, 1, 4);
            t.submit_synced(1, vec![(p_m, vec![])]);
            let _ = t.host.backend.take_submits();
            let wait_w8 = Wait { address: flag_mismatch, bytes: 8, comparison: 3, reference: 1, mask: u64::MAX };
            let wait_v9 = Wait { address: flag_mismatch, bytes: 4, comparison: 3, reference: 9, mask: u32::MAX as u64 };
            t.submit_synced(6, vec![(fill_list((va + 512) as u64, 8), vec![wait_w8])]);
            t.submit_synced(7, vec![(fill_list((va + 576) as u64, 9), vec![wait_v9])]);
            assert!(t.held.holds_work(6), "width mismatch must stay CPU-held");
            assert!(t.held.holds_work(7), "value mismatch must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // e5: Producer CB already completed (`value_fence >= seq`), yet memory still reads 0
            // (e.g., CPU overwrote back to 0): must NOT lower to GPU wait!
            let flag_done = (va + 640) as u64;
            let mut p_done = NativeList::default();
            p_done.write_value(flag_done, 1, 4);
            t.submit_synced(1, vec![(p_done, vec![])]);
            let _ = t.host.backend.take_submits();
            if let Some((vf, seq)) = t.lower.borrow().value_fences.get(&1).cloned() {
                t.host.backend.signal(&vf, seq);
            }
            let wait_done = Wait { address: flag_done, bytes: 4, comparison: 3, reference: 1, mask: u32::MAX as u64 };
            t.submit_synced(8, vec![(fill_list((va + 704) as u64, 10), vec![wait_done])]);
            assert!(t.held.holds_work(8), "completed producer without matching memory must stay CPU-held");
            assert!(t.host.backend.take_submits().is_empty());

            // e6: GPU fence rewind (`signal_queue` to a lower value) invalidates earlier committed signal.
            t.signal_queue(1, 30, 0, 10);
            t.signal_queue(1, 30, 0, 2); // GPU rewind!
            let _ = t.host.backend.take_submits();
            t.wait_queue(9, 30, 0, 10);
            t.submit_synced(9, vec![(fill_list((va + 768) as u64, 11), vec![])]);
            assert!(t.held.holds_work(9), "GPU fence rewind must invalidate earlier committed signal");
            assert!(t.host.backend.take_submits().is_empty());
        }

        drop(backing);
    }

    #[test]
    fn committed_fence_wait_does_not_lower_ahead_of_blocked_successor_or_survive_rewind() {
        use std::sync::atomic::{AtomicU32, Ordering};

        let va: usize = 0x5300_0000;
        let (backing, memory) = test_pool(304, va);
        let base = backing.0.as_ptr() as usize;
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        t.host.backend.set_in_flight(q1, 1);

        // Case A: [FenceWait(committed F1=5), FenceWait(uncommitted F2=1), Seg].
        // F1 must NOT retire into pending_gpu_waits while F2 blocks the queue; rewinding F1 and
        // later satisfying F2 must keep Seg CPU-held on F1 (never emitting a stale rewound wait).
        t.signal_queue(1, 10, 0, 5);
        let _ = t.host.backend.take_submits();
        t.wait_queue(2, 10, 0, 5);
        t.wait_queue(2, 11, 0, 1);
        t.submit_synced(2, vec![(fill_list(va as u64, 1), vec![])]);
        assert!(t.held.holds_work(2));
        assert!(
            t.lower.borrow().pending_gpu_waits.is_empty(),
            "committed FenceWait behind blocked FenceWait must not park in pending_gpu_waits"
        );
        assert!(t.host.backend.take_submits().is_empty());
        t.signal_cpu(10, 0, 0); // rewind F1
        t.signal_cpu(11, 0, 1); // satisfy F2
        assert!(t.held.holds_work(2), "rewound F1 must still hold queue 2 on CPU");
        assert!(t.host.backend.take_submits().is_empty());

        // Case B: [FenceWait(committed F3=5), Seg(unsatisfied ValueWait)].
        // F3 must NOT retire into pending_gpu_waits while Seg's ValueWait is unmet; rewinding F3
        // and later satisfying the ValueWait in memory must keep Seg CPU-held on F3.
        t.signal_queue(1, 12, 0, 5);
        let _ = t.host.backend.take_submits();
        t.wait_queue(3, 12, 0, 5);
        let val_wait = Wait {
            address: (va + 64) as u64,
            bytes: 4,
            comparison: 3,
            reference: 1,
            mask: u32::MAX as u64,
        };
        t.submit_synced(3, vec![(fill_list((va + 128) as u64, 2), vec![val_wait])]);
        assert!(t.held.holds_work(3));
        assert!(
            t.lower.borrow().pending_gpu_waits.is_empty(),
            "committed FenceWait before Segment with unsatisfied ValueWait must not park in pending_gpu_waits"
        );
        t.signal_cpu(12, 0, 0); // rewind F3
        unsafe { (&*((base + 64) as *const AtomicU32)).store(1, Ordering::Release) };
        t.pump();
        assert!(t.held.holds_work(3), "rewound F3 must still hold queue 3 after ValueWait resolves");
        assert!(t.host.backend.take_submits().is_empty());

        // Case C: [FenceWait(committed F4=5), Action(Unmade)].
        t.signal_queue(1, 13, 0, 5);
        let _ = t.host.backend.take_submits();
        t.wait_queue(4, 13, 0, 5);
        t.host.backend.refuse_fences.set(true);
        t.signal_queue(4, 14, 0, 1); // creates QueuedAction::Unmade
        assert!(t.held.holds_work(4));
        assert!(
            t.lower.borrow().pending_gpu_waits.is_empty(),
            "committed FenceWait before Unmade action must not park in pending_gpu_waits"
        );
        t.host.backend.refuse_fences.set(false);
        drop(backing);
    }

    #[test]
    fn unmade_fence_wait_retirement_does_not_block_later_gpu_wait_lowering() {
        let va: usize = 0x5400_0000;
        let (_backing, memory) = test_pool(305, va);
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        // Queue an Unmade FenceWait on queue 2 and retire it via CPU signal while fences fail.
        t.host.backend.refuse_fences.set(true);
        t.wait_queue(2, 50, 0, 1);
        assert!(t.held.holds_work(2));
        t.signal_cpu(50, 0, 1);
        assert!(!t.held.holds_work(2), "Unmade FenceWait retired via CPU signal");
        assert!(
            !t.lower.borrow().queue_items.contains_key(&2),
            "retired Unmade FenceWait must not leave a zombie entry in queue_items"
        );

        // Now enable fences and verify a later committed FenceWait on queue 2 lowers cleanly.
        t.host.backend.refuse_fences.set(false);
        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let f20 = t.fence(20, 0).unwrap();
        let f20_id = f20.0;
        t.host.backend.set_in_flight(q1, 1);
        t.signal_queue(1, 20, 0, 7);
        let _ = t.host.backend.take_submits();

        t.wait_queue(2, 20, 0, 7);
        t.submit_synced(2, vec![(fill_list(va as u64, 0x77), vec![])]);
        assert!(!t.held.holds_work(2), "later committed FenceWait must lower to GPU");
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].queue, q2);
        assert_eq!(subs[0].waits, vec![(f20_id, 7)]);
    }

    #[test]
    fn trailing_barrier_and_ping_pong_self_write_allow_value_wait_lowering() {
        let va: usize = 0x5500_0000;
        let (_backing, memory) = test_pool(306, va);
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        t.host.backend.set_in_flight(q1, 1);

        // Producer writes 1 at `va` then ends with a trailing `Cmd::Barrier`.
        let mut prod = NativeList::default();
        prod.write_value(va as u64, 1, 4);
        prod.barrier();
        t.submit_synced(1, vec![(prod, vec![])]);
        let prod_subs = t.host.backend.take_submits();
        assert_eq!(prod_subs.len(), 1);
        assert_eq!(
            prod_subs[0].signals.len(),
            1,
            "trailing Cmd::Barrier must not prevent extracting BottomOfPipe value write"
        );
        let (val_fence, val_seq) = prod_subs[0].signals[0];

        // Consumer waits for `va == 1`, then writes `va = 2` (ping-pong reuse of the same address).
        let mut cons = NativeList::default();
        cons.write_value(va as u64, 2, 4);
        let wait = Wait {
            address: va as u64,
            bytes: 4,
            comparison: 3, // EQUAL
            reference: 1,
            mask: u32::MAX as u64,
        };
        t.submit_synced(2, vec![(cons, vec![wait])]);
        assert!(
            !t.held.holds_work(2),
            "consumer ping-pong write after its own wait must not self-block GPU wait lowering"
        );
        let cons_subs = t.host.backend.take_submits();
        assert_eq!(cons_subs.len(), 1);
        assert_eq!(cons_subs[0].queue, q2);
        assert_eq!(cons_subs[0].waits, vec![(val_fence, val_seq)]);
    }

    #[test]
    fn exact_commit_progress_measures_ahead_of_signal_not_total_queue_depth() {
        let va: usize = 0x5600_0000;
        let (_backing, memory) = test_pool(307, va);
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let f30 = t.fence(30, 0).unwrap();
        let f30_id = f30.0;

        let sig_seq = MAX_GPU_WAIT_AHEAD + 2;
        // Producer commits signal at `sig_seq` with completed=0 (`ahead > MAX_GPU_WAIT_AHEAD` -> stay held).
        t.host.backend.set_in_flight(q1, sig_seq + 20);
        t.host.backend.set_progress(q1, sig_seq, 0);
        t.signal_queue(1, 30, 0, 1);
        let _ = t.host.backend.take_submits();

        // Even after 12 more producer CBs are committed, `ahead` is measured against `sig_seq`.
        t.host.backend.set_progress(q1, sig_seq + 12, 1);
        t.wait_queue(2, 30, 0, 1);
        t.submit_synced(2, vec![(fill_list(va as u64, 0xaa), vec![])]);
        assert!(t.held.holds_work(2), "ahead == MAX_GPU_WAIT_AHEAD + 1 must stay CPU-held");
        assert!(t.host.backend.take_submits().is_empty());

        // Advance completed by 1 -> `ahead == MAX_GPU_WAIT_AHEAD`, even while total committed is higher.
        t.host.backend.set_progress(q1, sig_seq + 12, 2);
        t.pump();
        assert!(
            !t.held.holds_work(2),
            "ahead == MAX_GPU_WAIT_AHEAD must lower cleanly despite additional CBs in flight"
        );
        let subs = t.host.backend.take_submits();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].queue, q2);
        assert_eq!(subs[0].waits, vec![(f30_id, 1)]);
    }

    #[test]
    fn pipelined_monotonic_and_adjacent_value_writes_lower_to_earliest_gpu_event() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let va: usize = 0x5700_0000;
        let (backing, memory) = test_pool(308, va);
        let base = backing.0.as_ptr() as usize;
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let q3 = *t.queue(3).unwrap();
        t.host.backend.set_in_flight(q1, 1);

        // 1. Adjacent 8-byte semaphore slots (`sem_a` and `sem_b = sem_a + 8`) + mid-list write
        // followed by a non-overlapping fill MUST both extract and lower cleanly.
        let sem_a = (va + 0x100) as u64;
        let sem_b = (va + 0x108) as u64;
        let other = (va + 0x200) as u64;
        unsafe {
            (&*((base + 0x100) as *const AtomicU64)).store(7067, Ordering::Release);
            (&*((base + 0x108) as *const AtomicU64)).store(7067, Ordering::Release);
        }
        let mut f1 = NativeList::default();
        f1.write_value(sem_a, 7068, 8);
        f1.write_value(sem_b, 7068, 8);
        f1.fill(other, 4, 0xaa);
        t.submit_synced(1, vec![(f1, vec![])]);
        let s1 = t.host.backend.take_submits();
        assert_eq!(s1.len(), 1);
        let (vf, seq1) = *s1[0].signals.last().expect("value_sig on frame 1");

        // 2. Pipelined frame 2 writes monotonic `7069` to `sem_a` on the SAME queue while frame 1
        // is still in flight.
        let mut f2 = NativeList::default();
        f2.write_value(sem_a, 7069, 8);
        t.submit_synced(1, vec![(f2, vec![])]);
        let s2 = t.host.backend.take_submits();
        assert_eq!(s2.len(), 1);
        let (vf2, seq2) = *s2[0].signals.last().expect("value_sig on frame 2");
        assert_eq!(vf, vf2);
        assert!(seq2 > seq1);

        // 3. Consumer on q2 waiting on `sem_a >= 7068` AND `sem_b >= 7068` lowers to `seq1`
        // (earliest matching signal, NOT blocked by frame 2's in-flight `7069`!).
        let w_a_68 = Wait { address: sem_a, bytes: 8, comparison: 7, reference: 7068, mask: u64::MAX };
        let w_b_68 = Wait { address: sem_b, bytes: 8, comparison: 7, reference: 7068, mask: u64::MAX };
        t.submit_synced(2, vec![(fill_list((va + 0x300) as u64, 1), vec![w_a_68, w_b_68])]);
        assert!(!t.held.holds_work(2), "adjacent + pipelined GREATER_EQUAL must lower");
        let c2 = t.host.backend.take_submits();
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].queue, q2);
        assert_eq!(c2[0].waits, vec![(vf, seq1)]);

        // 4. Even after frame 1 completes on GPU (advancing memory 7067 -> 7068), consumer on q3
        // waiting on `sem_a >= 7069` still lowers cleanly to `seq2`!
        unsafe { (&*((base + 0x100) as *const AtomicU64)).store(7068, Ordering::Release) };
        if let Some((f, _)) = t.lower.borrow().value_fences.get(&1).cloned() {
            t.host.backend.signal(&f, seq1);
        }
        let w_a_69 = Wait { address: sem_a, bytes: 8, comparison: 7, reference: 7069, mask: u64::MAX };
        t.submit_synced(3, vec![(fill_list((va + 0x400) as u64, 2), vec![w_a_69])]);
        assert!(!t.held.holds_work(3), "pipelined frame 2 GREATER_EQUAL must lower after frame 1 completes");
        let c3 = t.host.backend.take_submits();
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].queue, q3);
        assert_eq!(c3[0].waits, vec![(vf, seq2)]);
    }

    /// Work + same-queue signal via `submit_with_signals` is one execute, not two.
    #[test]
    fn submit_with_signals_attaches_to_single_execute() {
        let va: usize = 0x5800_0000;
        let (_backing, memory) = test_pool(309, va);
        let mut t = Title::new(EventWaitBackend::new(false), memory);
        t.set_texture_back(false);

        let q = *t.queue(1).unwrap();
        let f = t.fence(20, 0).unwrap();
        let f_id = f.0;

        t.submit_synced(1, vec![(fill_list(va as u64, 0x11), vec![])]);
        t.signal_queue(1, 20, 0, 7);
        let separate = t.host.backend.take_submits();
        assert_eq!(separate.len(), 2, "submit then signal must be two executes without coalescing");
        assert!(separate[0].passes > 0);
        assert_eq!(separate[1].signals, vec![(f_id, 7)]);
        assert_eq!(separate[1].passes, 0, "standalone signal is an empty CB");

        t.submit_with_signals(1, vec![(fill_list((va + 16) as u64, 0x22), vec![])], &[(20, 0, 9)]);
        let coalesced = t.host.backend.take_submits();
        assert_eq!(coalesced.len(), 1, "work + same-queue signal must share one execute");
        assert_eq!(coalesced[0].queue, q);
        assert!(coalesced[0].passes > 0);
        assert!(
            coalesced[0].signals.iter().any(|&(id, v)| id == f_id && v == 9),
            "fence signal must be attached to the work CB: {:?}",
            coalesced[0].signals
        );
    }

    /// Each producer queue must own its own internal `value_fence` so a fast producer queue
    /// completing a later `WriteValue` never prematurely satisfies a consumer's GPU wait on a
    /// slower producer queue's `WriteValue` or evicts the slower queue's in-flight entry.
    #[test]
    fn per_queue_value_fences_prevent_fast_queue_from_unblocking_slow_queue_waiter() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let va: usize = 0x5900_0000;
        let (backing, memory) = test_pool(310, va);
        let base = backing.0.as_ptr() as usize;
        let mut t = Title::new(EventWaitBackend::new(true), memory);
        t.set_texture_back(false);

        let q1 = *t.queue(1).unwrap();
        let q2 = *t.queue(2).unwrap();
        let q3 = *t.queue(3).unwrap();
        let q4 = *t.queue(4).unwrap();
        t.host.backend.set_in_flight(q1, 1);
        t.host.backend.set_in_flight(q2, 1);

        let sem_a = (va + 0x100) as u64;
        let sem_b = (va + 0x108) as u64;
        unsafe {
            (&*((base + 0x100) as *const AtomicU64)).store(1682, Ordering::Release);
            (&*((base + 0x108) as *const AtomicU64)).store(1682, Ordering::Release);
        }

        // Slow producer Q1 writes sem_a = 1683; fast producer Q2 writes sem_b = 1683.
        let mut prod1 = NativeList::default();
        prod1.write_value(sem_a, 1683, 8);
        t.submit_synced(1, vec![(prod1, vec![])]);
        let s1 = t.host.backend.take_submits();
        assert_eq!(s1.len(), 1);
        let (vf1, seq1) = *s1[0].signals.last().expect("Q1 value_fence signal");

        let mut prod2 = NativeList::default();
        prod2.write_value(sem_b, 1683, 8);
        t.submit_synced(2, vec![(prod2, vec![])]);
        let s2 = t.host.backend.take_submits();
        assert_eq!(s2.len(), 1);
        let (vf2, seq2) = *s2[0].signals.last().expect("Q2 value_fence signal");

        assert_ne!(
            vf1, vf2,
            "distinct producer queues must use distinct internal value_fences"
        );

        // Consumer Q3 waits on Q1's sem_a >= 1683 -> lowers to (vf1, seq1).
        let wait_a = Wait {
            address: sem_a,
            bytes: 8,
            comparison: 7,
            reference: 1683,
            mask: u64::MAX,
        };
        t.submit_synced(3, vec![(fill_list((va + 0x200) as u64, 1), vec![wait_a])]);
        assert!(!t.held.holds_work(3));
        let c3 = t.host.backend.take_submits();
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].queue, q3);
        assert_eq!(c3[0].waits, vec![(vf1, seq1)]);

        // Fast producer Q2 completes on GPU BEFORE slow producer Q1 finishes.
        let (vf1_rc, _) = t.lower.borrow().value_fences.get(&1).cloned().expect("vf1");
        let (vf2_rc, _) = t.lower.borrow().value_fences.get(&2).cloned().expect("vf2");
        t.host.backend.signal(&vf2_rc, seq2);
        assert!(
            t.host.backend.completed(&vf1_rc) < seq1,
            "fast Q2 completion must NEVER prematurely advance slow Q1's value_fence"
        );

        // A second consumer Q4 waiting on Q1's sem_a >= 1683 must STILL see Q1's live
        // CommittedValueWrite and lower onto (vf1, seq1) (not prematurely evicted by Q2!).
        t.submit_synced(4, vec![(fill_list((va + 0x280) as u64, 2), vec![wait_a])]);
        assert!(!t.held.holds_work(4));
        let c4 = t.host.backend.take_submits();
        assert_eq!(c4.len(), 1);
        assert_eq!(c4[0].queue, q4);
        assert_eq!(c4[0].waits, vec![(vf1, seq1)]);

        // Forgetting Q2 cleans up only Q2's internal value_fence.
        t.forget_queue(2);
        assert!(!t.lower.borrow().value_fences.contains_key(&2));
        assert!(t.lower.borrow().value_fences.contains_key(&1));
    }

    #[test]
    fn trailing_value_writes_extracted_across_non_compute_and_targeted_barriers() {
        let va: u64 = 0x5400_0000;

        // Fallback 1-byte Fill tail followed by NonComputeBarrier must still extract the 4-byte write.
        let mut list_nc = NativeList::<EventWaitBackend>::default();
        for (i, b) in 0x0403_0201u32.to_le_bytes().into_iter().enumerate() {
            list_nc.fill(va + i as u64, 1, b);
        }
        list_nc.non_compute_barrier();
        assert_eq!(
            extract_trailing_value_writes(&[&list_nc]),
            vec![(va, 4, 0x0403_0201u64, false)],
            "trailing NonComputeBarrier must not hide trailing 1-byte Fill value writes"
        );

        // Fallback 1-byte Fill tail followed by BufferBarrierTargeted must still extract the 8-byte write.
        let mut list_tgt = NativeList::<EventWaitBackend>::default();
        let val64 = 0x1122_3344_5566_7788u64;
        for (i, b) in val64.to_le_bytes().into_iter().enumerate() {
            list_tgt.fill(va + 16 + i as u64, 1, b);
        }
        list_tgt.barrier_buffers_targeted(&[(va + 0x1000, va + 0x2000)]);
        assert_eq!(
            extract_trailing_value_writes(&[&list_tgt]),
            vec![(va + 16, 8, val64, false)],
            "trailing BufferBarrierTargeted must not hide trailing 1-byte Fill value writes"
        );

        // Explicit write_value followed by both barrier kinds also extracts cleanly.
        let mut list_exp = NativeList::<EventWaitBackend>::default();
        list_exp.write_value(va + 32, 0xDEAD_BEEF, 4);
        list_exp.non_compute_barrier();
        list_exp.barrier_buffers_targeted(&[(va + 0x2000, va + 0x3000)]);
        assert_eq!(
            extract_trailing_value_writes(&[&list_exp]),
            vec![(va + 32, 4, 0xDEAD_BEEFu64, false)],
        );
    }
}
