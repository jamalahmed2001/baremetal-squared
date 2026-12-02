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
//! waits stay on the CPU until the backend reports completion (Metal's ~5 s event-wait limit).
//! `VICTORY_FRAME_DEPTH`≥2 promotes a wait to a GPU event wait once its producer is in flight,
//! so host prep of the waiter can overlap that GPU work.

use super::host::NativeHost;
use super::list::{Binding, Cmd, ComputePso, NativeList, Root};
use super::memory::PoolTable;
use crate::hold::{Held, Item, ValueWait, World};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use victory_backend::resources::{Format, GraphicsBackend, PresentBackend};
#[cfg(target_os = "macos")]
use victory_metal::frame_time::{Metric, Timer};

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
    done: Vec<(NativeList<B>, Vec<Wait>)>,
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
    /// The recording was moved to the submit thread (`VICTORY_SUBMIT_THREAD`); until `Reset`,
    /// another submission of the list reuses the kept recording.
    pub taken: bool,
    /// `VICTORY_PENDING_LOCAL` LOCK_BATCH ops for this list (drained under TITLE in glue).
    pub(crate) pending_local: Vec<PendingLocalOp>,
}

/// The formats of a draw's bound colour and depth targets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TargetFormats {
    pub color: Vec<Format>,
    pub depth: Option<Format>,
}

#[derive(Clone, Debug)]
pub(crate) enum PendingLocalOp {
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchThreads {
        threads: [u32; 3],
    },
    DispatchMesh {
        groups: [u32; 3],
        record: Option<u64>,
        count: Option<u64>,
        stride: u32,
        n: u32,
    },
    ExecuteIndirect {
        command: crate::signature::Command,
        stride: u32,
        max: u32,
        records: u64,
        count: Option<u64>,
    },
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    SetHeaps {
        heaps: Vec<usize>,
    },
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
            taken: false,
            pending_local: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> TitleList<B> {
    /// `Reset`.
    pub fn reset(&mut self) {
        *self = TitleList::default();
    }

    /// A wait recorded at the current position: at the start of the segment if it has no commands
    /// yet, else the segment ends here and the wait starts the next one (state carries over).
    pub fn wait(&mut self, w: Wait) {
        if !self.list.is_empty() {
            let segment = self.list.cut();
            self.done
                .push((segment, std::mem::replace(&mut self.waits, vec![w])));
            self.cuts += 1;
        } else {
            self.waits.push(w);
        }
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
    /// Title textures detiled (again) because their memory changed.
    pub detiles: u64,
    /// Textures whose layout the host cannot detile (counted once per content).
    pub undetilable: u64,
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
    /// A guessed graphics pipeline (`VICTORY_GUESS_GRAPHICS`): made, per target formats and
    /// vertex strides, at its draws.
    Guess(Rc<Guessed<B>>),
    /// A guessed graphics slot without a vertex producer.
    #[cfg(target_os = "macos")]
    Skipped,
    /// The host refused it (the reason is logged and counted once); work using it is dropped.
    Refused,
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
            Pipe::Refused => Pipe::Refused,
        }
    }
}

/// The shaders of a guessed pipeline and the host pipelines made from them so far.
pub struct Guessed<B: GraphicsBackend> {
    pub vs: Arc<victory_shader::emit::HostShader>,
    pub ps: Option<Arc<victory_shader::emit::HostShader>>,
    pub name: String,
    /// The pipeline's state with the targets of its draw ([`Graphics::for_draw`] completes it).
    pub state: super::state::Graphics,
    /// The vertex shader's container, translated again for rectangle lists at the first such draw.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) vs_source: Arc<crate::pipeline::Shader>,
    /// By the formats and strides they were made for.
    pub made: std::cell::RefCell<HashMap<String, Pipe<B>>>,
}

/// An operation that must keep its place between list submissions in the held FIFO.
enum QueuedAction<B: PresentBackend + super::host::DescriptorBackend> {
    Signal(Rc<B::Queue>, Rc<B::Fence>, u64),
    /// Signal whose backend queue or fence could not be made yet (#532): title keys, fence
    /// initial value, signal value. Remade each pump; never dropped.
    Unmade(usize, usize, u64, u64),
    Present(Rc<B::Queue>, Rc<B::Surface>, Vec<Rc<B::Texture>>),
}

/// Who asked a fence to reach `want`, for stall attribution (`Title::stuck`).
struct FenceRequest {
    want: u64,
    since: std::time::Instant,
    queue: usize,
    action: usize,
    /// Cleared while the Signal item is still in the held FIFO; set once `host.execute` accepted it.
    submitted: bool,
}

type FlowSnap<T> = (u32, String, Rc<T>, u32, [usize; 3]);

pub struct Title<B: PresentBackend + super::host::DescriptorBackend> {
    pub host: NativeHost<B>,
    /// Host pipelines by title pipeline object, made at first use.
    pub pipelines: HashMap<usize, Pipe<B>>,
    /// Rectangle-output variants, separate from ordinary and guessed-strip pipelines.
    pub rect_pipes: HashMap<(usize, TargetFormats), Pipe<B>>,
    /// Host pipelines of the console's pipelines (whose state names no target formats) by title
    /// pipeline object and the targets of the draw ([`super::console_state`]).
    pub console_pipes: HashMap<(usize, TargetFormats), Pipe<B>>,
    /// Host pipelines of compute pipelines dispatched with thread counts (`DispatchX`), whose
    /// shader is translated for that, by title pipeline object.
    pub thread_pipes: HashMap<usize, Pipe<B>>,
    /// `VICTORY_TRACE_FLOW_SNAP`: copies of a colour target made on the GPU in the middle of a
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
    /// Sampled textures realized but not yet uploaded once.
    pub(super) unloaded: std::collections::HashSet<usize>,
    /// Submission sync serial advanced by `Title::sync_jobs_within`, used to expire `hot_keys`
    /// after `HOT` submissions even when a round-robin probe budget cannot visit all of them.
    pub(super) sync_serial: u64,
    /// Keys of textures currently in the fast per-submission probe set (`hot_until > 0`).
    pub(super) hot_keys: Vec<usize>,
    /// Round-robin cursor into `hot_keys` when the time budget ends before all are probed.
    pub(super) hot_cursor: usize,
    /// Keys of textures whose last upload was blank, probed after `hot_keys` until written.
    pub(super) blank_keys: Vec<usize>,
    pub(super) blank_cursor: usize,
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
    /// Placed textures indexed by physical `(pool_id, pool_offset)`: `(key, chunk_len)` entries,
    /// so VA aliases over the same pool pages detect overlaps across addresses too.
    pub(super) placed_pools: HashMap<usize, std::collections::BTreeMap<u64, Vec<(usize, u64)>>>,
    /// Physical pool chunks indexed in [`Self::placed_pools`] per texture key, for O(1) removal.
    pub(super) placed_chunks: HashMap<usize, Vec<(usize, u64, u64)>>,
    /// The largest physical chunk length in [`Self::placed_pools`].
    pub(super) placed_pool_reach: u64,
    /// Title textures whose host texture is another's, laid out identically over the same memory
    /// ([`Self::realize`]): that other key (in `textures`), and their own description.
    pub(super) copies_of: HashMap<usize, (usize, super::textures::TextureInfo)>,
    /// Keys in `textures` by the title memory they start at.
    pub(super) at_memory: HashMap<usize, Vec<usize>>,
    /// Keys in `textures` by their contiguous physical `(pool_id, pool_offset)` start.
    pub(super) at_pool: HashMap<(usize, u64), Vec<usize>>,
    /// Keys whose host texture keeps every level whatever `VICTORY_TEXTURE_DROP_TOP_MIP` says: a
    /// GPU copy named a level it would have been made without ([`Self::full_levels`]).
    pub(super) full: std::collections::HashSet<usize>,
    /// Textures a draw that takes views from the heap at indices in its constants named, with the
    /// submission (`sync_serial`) it was recorded before (`textures/bake.rs`): kept meanwhile.
    pub(super) heap_read: HashMap<usize, u64>,
    /// What the last full ensure of each heap entry (heap start, index) left (`VICTORY_ENSURE_MEMO`).
    pub(super) ensure_memo: HashMap<(u64, usize), super::textures::bake::EnsureMemo>,
    /// Resource objects the GPU writes whose texture placed views over the same memory cannot
    /// show (block-compressed views of plain texels of the block's size): the views' keys, and
    /// the submission (`sync_serial`) through which the object's texture is copied into theirs
    /// ([`Self::alias_copies`]).
    pub(super) alias_copies: HashMap<usize, (Vec<usize>, u64)>,
    /// Placed copies another placement covered, mapped to the displacing key; given up once safe
    /// ([`Self::give_up_covered`]). The GPU epoch when covered is in [`Self::covered_epoch`].
    pub(super) covered: HashMap<usize, usize>,
    /// `gpu_epoch` when each covered key was first marked, for budget eviction after that epoch retires.
    pub(super) covered_epoch: HashMap<usize, u64>,
    /// The covered copies [`Self::give_up_covered`] has still to check in its current sweep.
    pub(super) covered_queue: Vec<usize>,
    /// Give up covered copies by clearing the entries that show them, unless
    /// `VICTORY_COVERED_CLEAR=0` (upstream's wait: a covered copy goes once no entry shows it).
    /// Neither is right: clearing nulls textures the title samples, and the wait's extra copies
    /// came with GPU hangs as the opening cutscene starts (docs/native-host.md, "The opening
    /// cutscene's outfit"; "Interior lighting after the merge", cause 2).
    pub(super) covered_clear: bool,
    pub(super) covered_history: super::textures::CoveredHistory,
    /// Covered placed copies evicted under a budget (`give_up_covered`), so if a descriptor
    /// mirror or table scan realizes one again while a newer overlapping placement is still live,
    /// it is marked covered again instead of pinning duplicate memory permanently.
    pub(super) covered_evicted: std::collections::HashSet<usize>,
    /// Live sampled textures whose leading unmapped fine mips were trimmed on creation, plus the
    /// [`PoolTable::generation`] last checked for newly mapped fine mips (`upgrade_trimmed_textures`).
    pub(super) trimmed: std::collections::HashSet<usize>,
    pub(super) trimmed_pool_gen: u64,
    /// Monotonic GPU submission epoch advanced on each executed piece, and the highest epoch whose
    /// in-flight work has completed across all queues.
    pub(super) gpu_epoch: u64,
    pub(super) retired_epoch: u64,
    pub(super) queue_fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    pub(super) pending_epochs: VecDeque<(u64, Vec<(Rc<B::Fence>, u64)>)>,
    /// In-flight bottom-of-pipe value writes: address → (fence, fence_value, written, bytes).
    pending_writes: HashMap<u64, Vec<(Rc<B::Fence>, u64, u64, u8)>>,
    /// Per-queue GPU fence waits to attach to the next `host.execute` (`VICTORY_FRAME_DEPTH`).
    pending_gpu_waits: HashMap<usize, Vec<(Rc<B::Fence>, u64)>>,
    /// When `VICTORY_TRACE_MEMORY` last logged ([`Self::trace_memory`]).
    pub(super) memory_logged: Option<std::time::Instant>,
    /// `VICTORY_PLACED_AGAIN=1`: a description placed again over other bytes than its copy holds
    /// is read again at once ([`Self::placed_again`]). Off by default: not shown to help in a
    /// run, and it writes into host textures work in flight may use (docs/native-host.md, "The
    /// opening cutscene's outfit").
    pub(super) reread_placed: bool,
    /// What `VICTORY_TRACE_STALE` remembers between its checks.
    pub(super) stale: super::textures::StaleAudit,
    /// Resource objects whose host texture placed views name too: each view's address, key and
    /// description.
    pub(super) shared: HashMap<usize, Vec<(u64, usize, super::textures::TextureInfo)>>,
    queues: HashMap<usize, Rc<B::Queue>>,
    fences: HashMap<usize, Rc<B::Fence>>,
    pub(super) held: Held<Rc<NativeList<B>>>,
    #[cfg(target_os = "macos")]
    timer_pump_handoff: super::timer_coalesce::PumpHandoff,
    /// Operations held behind work, indexed by the token in a FIFO Signal item.
    actions: HashMap<usize, QueuedAction<B>>,
    /// How many of `actions` are [`QueuedAction::Unmade`] (#532).
    unmade: usize,
    next_action: usize,
    /// Highest value each fence was told to reach, who queued that signal, and when (diagnostics).
    requested: HashMap<usize, FenceRequest>,
    /// Unique wait tokens retain fence instances independently of title address reuse.
    waiting: HashMap<usize, Rc<B::Fence>>,
    pub stats: Stats,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    pub fn new(backend: B, memory: Arc<PoolTable>) -> Self {
        let host = NativeHost::with_memory(backend, memory);
        host.collect_written(std::env::var("VICTORY_TEXTURE_BACK").as_deref() == Ok("1"));
        Title {
            host,
            pipelines: HashMap::new(),
            rect_pipes: HashMap::new(),
            console_pipes: HashMap::new(),
            thread_pipes: HashMap::new(),
            flow_snaps: Vec::new(),
            shaders: Default::default(),
            compile_wait: std::time::Duration::MAX,
            libraries: Default::default(),
            textures: Default::default(),
            budget: Default::default(),
            back: Default::default(),
            unloaded: std::collections::HashSet::new(),
            sync_serial: 0,
            hot_keys: Vec::new(),
            hot_cursor: 0,
            blank_keys: Vec::new(),
            blank_cursor: 0,
            probe_buf: Vec::new(),
            surface: None,
            pending: HashMap::new(),
            placed: Default::default(),
            shared: HashMap::new(),
            placed_reach: 0,
            placed_pools: HashMap::new(),
            placed_chunks: HashMap::new(),
            placed_pool_reach: 0,
            copies_of: HashMap::new(),
            at_memory: HashMap::new(),
            at_pool: HashMap::new(),
            full: Default::default(),
            heap_read: HashMap::new(),
            ensure_memo: HashMap::new(),
            alias_copies: HashMap::new(),
            covered: Default::default(),
            covered_epoch: Default::default(),
            covered_queue: Default::default(),
            covered_clear: std::env::var("VICTORY_COVERED_CLEAR").as_deref() != Ok("0"),
            covered_history: Default::default(),
            covered_evicted: Default::default(),
            trimmed: Default::default(),
            trimmed_pool_gen: 0,
            gpu_epoch: 0,
            retired_epoch: 0,
            queue_fences: HashMap::new(),
            pending_epochs: VecDeque::new(),
            pending_writes: HashMap::new(),
            pending_gpu_waits: HashMap::new(),
            memory_logged: None,
            reread_placed: std::env::var("VICTORY_PLACED_AGAIN").as_deref() == Ok("1"),
            stale: Default::default(),
            queues: HashMap::new(),
            fences: HashMap::new(),
            requested: HashMap::new(),
            waiting: HashMap::new(),
            held: Held::new(),
            #[cfg(target_os = "macos")]
            timer_pump_handoff: Default::default(),
            actions: HashMap::new(),
            unmade: 0,
            next_action: 0,
            stats: Stats::default(),
        }
    }

    fn queue(&mut self, key: usize) -> Result<Rc<B::Queue>, String> {
        if let Some(q) = self.queues.get(&key) {
            return Ok(q.clone());
        }
        let q = Rc::new(self.host.backend.create_queue()?);
        self.queues.insert(key, q.clone());
        Ok(q)
    }

    /// The backend fence of title fence `key`, made with `initial` the first time.
    pub fn fence(&mut self, key: usize, initial: u64) -> Result<Rc<B::Fence>, String> {
        if let Some(f) = self.fences.get(&key) {
            return Ok(f.clone());
        }
        let f = Rc::new(self.host.backend.create_fence(initial)?);
        self.fences.insert(key, f.clone());
        Ok(f)
    }

    /// The title released fence `key`.
    pub fn forget_fence(&mut self, key: usize) {
        self.fences.remove(&key);
        self.requested.remove(&key);
    }

    /// The title released queue `key`; held work stays held (the title does not do it).
    pub fn forget_queue(&mut self, key: usize) {
        self.queues.remove(&key);
    }

    /// Every title fence with a backend fence and the value it has completed: what the title's own
    /// copy of the value (read from memory) is raised to.
    pub fn completed(&mut self) -> Vec<(usize, u64)> {
        let values: Vec<(usize, u64)> = self
            .fences
            .iter()
            .map(|(k, f)| (*k, self.host.backend.completed(f)))
            .collect();
        for &(key, done) in &values {
            if self.requested.get(&key).is_some_and(|r| done >= r.want) {
                self.requested.remove(&key);
            }
        }
        // After the values are read: the work they cover is done, so what it wrote is in title
        // memory before the title sees them.
        self.copy_back();
        values
    }

    /// Fence `key`'s completed value (made with `initial` if it has no backend fence yet).
    pub fn fence_value(&mut self, key: usize, initial: u64) -> u64 {
        let value = match self.fence(key, initial) {
            Ok(f) => self.host.backend.completed(&f),
            Err(_) => initial,
        };
        // As in `completed`: read first, then copy back.
        self.copy_back();
        value
    }

    /// `ID3D12Fence::Signal`: the value is reached now; queues waiting for it go on.
    pub fn signal_cpu(&mut self, key: usize, initial: u64, value: u64) {
        if let Ok(f) = self.fence(key, initial) {
            self.host.backend.signal(&f, value);
        }
        self.pump();
    }

    /// Whether fence `key` reached `value`; pumps held work first, so that a wait for a fence
    /// signalled behind a memory-value wait can make progress when the caller polls.
    pub fn try_wait(&mut self, key: usize, initial: u64, value: u64) -> bool {
        self.pump();
        self.fence_value(key, initial) >= value
    }

    /// `ExecuteCommandLists` on title queue `queue`: the lists' segments join what the queue holds
    /// and whatever may run goes to the GPU.
    pub fn submit(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        let named = self.keep_named(segments.iter().map(|(l, _)| l));
        self.sync_dirty();
        self.submit_synced(queue, segments);
        self.let_named_go(named);
    }

    /// [`Self::submit`] once the textures are in step with title memory ([`Self::sync_dirty`]).
    pub fn submit_synced(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        self.hold_segments(queue, segments);
        self.pump();
    }

    /// Push segments onto the held FIFO without pumping (for TITLE release between pieces).
    pub fn hold_segments(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        for (list, waits) in segments {
            self.stats.segments += 1;
            let waits: Vec<ValueWait> = waits.into_iter().map(Into::into).collect();
            self.held.push(queue, Item::Segment(Rc::new(list), waits));
        }
        // After the lists: what they wrote into objects that placed views of other formats read.
        if let Some(copies) = self.alias_copy_list() {
            self.stats.segments += 1;
            self.held.push(queue, Item::Segment(Rc::new(copies), Vec::new()));
        }
    }

    /// `ID3D12CommandQueue::Signal`: retain the action at its queue's head
    /// until submission succeeds, including when no earlier work is held.
    pub fn signal_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        let n = self.next_action;
        self.next_action += 1;
        let now = std::time::Instant::now();
        let replace = self
            .requested
            .get(&fence)
            .is_none_or(|r| value > r.want);
        if replace {
            self.requested.insert(
                fence,
                FenceRequest {
                    want: value,
                    since: now,
                    queue,
                    action: n,
                    submitted: false,
                },
            );
        }
        let action = match (self.queue(queue), self.fence(fence, initial)) {
            (Ok(q), Ok(f)) => QueuedAction::Signal(q, f, value),
            (q, f) => {
                let error = q.err().or(f.err()).unwrap_or_default();
                tracing::warn!(%error, "a queue's fence signal has no backend queue or fence yet; retaining it");
                self.unmade += 1;
                QueuedAction::Unmade(queue, fence, initial, value)
            }
        };
        self.actions.insert(n, action);
        self.held.push(queue, Item::Signal(n, 0));
        self.pump();
    }

    /// Queue waits remain on the CPU until completion, including committed producers.
    /// Depth ≥ 2 may promote a committed producer to a GPU wait in [`Self::promote_waits`].
    pub fn wait_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        let Ok(f) = self.fence(fence, initial) else { return };
        if self.held.holds_work(queue) || self.host.backend.completed(&f) < value {
            #[cfg(target_os = "macos")]
            if let Some(r) = self.requested.get(&fence) {
                super::exec::note_fence_edge(r.queue, queue);
            }
            let token = self.next_action;
            self.next_action += 1;
            self.waiting.insert(token, f);
            self.held.push(queue, Item::FenceWait(token, value));
        }
        self.pump();
    }

    /// A conservative O(1) summary published before releasing TITLE. GPU completion can
    /// discharge these obligations but cannot create one; every producer holds TITLE.
    #[cfg(target_os = "macos")]
    pub(super) fn timer_needed(&self) -> bool {
        !self.held.is_empty()
            || !self.requested.is_empty()
            || self.back.has_pending()
            || self.host.holds_fills()
    }

    /// A timer pass may publish fences without running a queue pump. Give an
    /// imminent submit one tick when coalesce is on (BareMetalVI #721).
    #[cfg(target_os = "macos")]
    pub(super) fn timer_should_pump(&mut self, submit_imminent: bool) -> bool {
        !self.held.is_empty() && self.timer_pump_handoff.should_run(submit_imminent)
    }

    /// Drop completed value-write records so promotions do not wait on retired fences.
    fn prune_pending_writes(&mut self) {
        self.pending_writes.retain(|_, entries| {
            entries.retain(|(f, v, _, _)| self.host.backend.completed(f) < *v);
            !entries.is_empty()
        });
    }

    /// Whether every memory wait can be ordered by an in-flight value-write fence.
    /// GTA's frame-word waits are `GREATER_EQUAL` on a bottom-of-pipe write; EQUAL is rarer.
    fn memory_waits_promotable(
        pending_writes: &HashMap<u64, Vec<(Rc<B::Fence>, u64, u64, u8)>>,
        waits: &[ValueWait],
    ) -> Option<Vec<(Rc<B::Fence>, u64)>> {
        if waits.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        for w in waits {
            let entries = pending_writes.get(&w.address)?;
            let found = entries
                .iter()
                .find(|(_, _, written, bytes)| write_satisfies_wait(*written, *bytes, w))?;
            out.push((found.0.clone(), found.1));
        }
        Some(out)
    }

    /// Depth ≥ 2: turn CPU-held waits whose producers are in flight into GPU event waits.
    fn promote_waits(&mut self) {
        let depth = super::frame_depth::frame_depth();
        if depth <= 1 || self.held.is_empty() {
            return;
        }
        #[cfg(target_os = "macos")]
        if super::exec::title_free() {
            super::exec::with_pending_writes_order(|| self.prune_pending_writes());
        } else {
            self.prune_pending_writes();
        }
        #[cfg(not(target_os = "macos"))]
        self.prune_pending_writes();

        // Fence waits: producer Signal already submitted → empty CB that only waits.
        let candidates: Vec<(usize, usize, u64)> = {
            let waiting = &self.waiting;
            let requested = &self.requested;
            let fences = &self.fences;
            let host = &self.host;
            self.held
                .take_promotable_fence_waits(|token, value| {
                    let Some(f) = waiting.get(&token) else {
                        return false;
                    };
                    if host.backend.completed(f) >= value {
                        return false;
                    }
                    // Title fence key whose backend Rc is this wait's fence and whose Signal submitted.
                    requested.iter().any(|(key, r)| {
                        r.submitted
                            && r.want >= value
                            && fences.get(key).is_some_and(|tf| Rc::ptr_eq(tf, f))
                    })
                })
        };
        for (queue, token, value) in candidates {
            let Some(f) = self.waiting.remove(&token) else {
                continue;
            };
            let Some(q) = self.queues.get(&queue).cloned() else {
                self.waiting.insert(token, f);
                continue;
            };
            if let Err(e) = self.host.execute(&q, &[], &[(&f, value)], &[]) {
                tracing::warn!(error = %e, "frame-depth fence wait was not queued; retaining CPU hold");
                self.waiting.insert(token, f);
                self.held.push(queue, Item::FenceWait(token, value));
                continue;
            }
            #[cfg(target_os = "macos")]
            victory_metal::frame_time::count(victory_metal::frame_time::Metric::FencePromote, 1);
        }

        // Memory waits: each EQUAL wait matches an in-flight value write → clear waits, attach fences.
        #[cfg(target_os = "macos")]
        let mem = if super::exec::title_free() {
            super::exec::with_pending_writes_order(|| {
                let pending_writes = &self.pending_writes;
                self.held.take_promotable_segment_waits(|waits| {
                    Self::memory_waits_promotable(pending_writes, waits)
                })
            })
        } else {
            let pending_writes = &self.pending_writes;
            self.held.take_promotable_segment_waits(|waits| {
                Self::memory_waits_promotable(pending_writes, waits)
            })
        };
        #[cfg(not(target_os = "macos"))]
        let mem = {
            let pending_writes = &self.pending_writes;
            self.held.take_promotable_segment_waits(|waits| {
                Self::memory_waits_promotable(pending_writes, waits)
            })
        };
        for (queue, fences) in mem {
            self.pending_gpu_waits.entry(queue).or_default().extend(fences);
            #[cfg(target_os = "macos")]
            victory_metal::frame_time::count(victory_metal::frame_time::Metric::MemWaitPromote, 1);
        }
    }

    /// Runs the heads of held queues that may run, until none can.
    /// Returns whether any piece ran or fence-wait retired (for the timer's backoff).
    pub fn pump(&mut self) -> bool {
        self.pump_budget(None)
    }

    /// Drain only one title queue's pending FIFO (`VICTORY_EXEC` step 2).
    pub fn pump_queue(&mut self, queue: usize) -> bool {
        self.pump_budget_queue(queue, None)
    }

    /// Queue ids with pending execute work.
    pub fn pending_queues(&self) -> Vec<usize> {
        self.held.pending_queues()
    }

    /// Take one queue FIFO for TRANSLATE (`VICTORY_EXEC=split`).
    #[cfg(target_os = "macos")]
    pub(crate) fn take_queue_fifo(
        &mut self,
        queue: usize,
    ) -> crate::hold::Fifo<Rc<NativeList<B>>> {
        self.held.take_fifo(queue)
    }

    /// Restore FIFO remainder after COMMIT.
    #[cfg(target_os = "macos")]
    pub(crate) fn put_queue_fifo(
        &mut self,
        queue: usize,
        fifo: crate::hold::Fifo<Rc<NativeList<B>>>,
    ) {
        self.held.put_fifo(queue, fifo);
    }

    /// Like [`Self::pump`], but stops after `max_pieces` host executes when set.
    /// Callers that release TITLE between pieces use `Some(1)` so recording can continue
    /// while the GPU runs the piece just committed.
    pub fn pump_budget(&mut self, max_pieces: Option<u32>) -> bool {
        self.pump_budget_filter(None, max_pieces)
    }

    fn pump_budget_queue(&mut self, queue: usize, max_pieces: Option<u32>) -> bool {
        self.pump_budget_filter(Some(queue), max_pieces)
    }

    fn pump_budget_filter(&mut self, only: Option<usize>, max_pieces: Option<u32>) -> bool {
        #[cfg(target_os = "macos")]
        if super::BLOCK_TITLE_PUMP.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        #[cfg(target_os = "macos")]
        self.timer_pump_handoff.pumped();
        #[cfg(target_os = "macos")]
        let _pump = Timer::counted(Metric::Pump, Metric::Pumps);
        // Value writes of a submission that never committed, held for a fence value (#484).
        self.host.pay_held_fills();
        self.make_unmade_signals();
        if self.held.is_empty() {
            return false;
        }
        // Feed-ahead: re-promote between piece encodes under TITLE so the next
        // CB can queue while the producer's GPU still runs. Segment-per-execute
        // flush is separate (`VICTORY_FEED_FLUSH_SEGMENTS`) — default off so
        // pieces stay fat enough for the GPU to hold its clock.
        // Prep-ahead (`VICTORY_PREP_AHEAD`): commit the first ready piece so the GPU
        // starts, defer the rest, then burst-flush so the queue does not gap.
        if !super::feed_ahead::feed_ahead() {
            self.promote_waits();
            let flush = super::frame_depth::frame_depth() >= 2;
            return self.pump_held(only, max_pieces, flush);
        }
        let flush = super::feed_ahead::flush_each_segment();
        let burst = super::feed_ahead::prep_ahead();
        if burst {
            self.host.backend.begin_commit_burst();
        }
        let mut any = false;
        loop {
            let stall = std::time::Instant::now();
            self.promote_waits();
            if self.pump_held(only, Some(1), flush) {
                any = true;
                continue;
            }
            // Stalled on a CPU-polled wait: flush deferred CBs so the GPU can
            // produce the bottom-of-pipe write, then promote and retry once.
            if burst && self.host.backend.flush_commit_burst() {
                self.promote_waits();
                if self.pump_held(only, Some(1), flush) {
                    any = true;
                    self.host.backend.begin_commit_burst();
                    continue;
                }
            }
            #[cfg(target_os = "macos")]
            if !self.held.is_empty() {
                victory_metal::frame_time::count(
                    victory_metal::frame_time::Metric::DepStall,
                    stall.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                );
            }
            break;
        }
        if burst {
            self.host.backend.end_commit_burst();
        }
        any
    }

    /// Shared by pump and split COMMIT: epoch/copy-back signals, pending_writes, gpu_epoch, back.
    fn execute_held_piece(&mut self, queue: usize, lists: Vec<Rc<NativeList<B>>>) {
        #[cfg(target_os = "macos")]
        super::exec::note_flag_off_piece(
            queue,
            lists.iter().map(|l| Rc::as_ptr(l) as usize).collect(),
        );
        #[cfg(target_os = "macos")]
        if super::exec::title_free() {
            super::exec::note_piece();
        } else {
            self.stats.pieces += 1;
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.stats.pieces += 1;
        }
        // A queue the title released while its work was held, or one that could not be made
        // when the work came, is made now: dropped, the work lost its value writes (#532).
        let q = match self.queues.get(&queue) {
            Some(q) => q.clone(),
            None => match self.host.backend.create_queue() {
                Ok(q) => self.queues.entry(queue).or_insert(Rc::new(q)).clone(),
                Err(e) => {
                    let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
                    let paid = self.host.pay_fills_on_cpu(&refs);
                    #[cfg(target_os = "macos")]
                    if super::exec::title_free() {
                        super::exec::note_refused();
                    } else {
                        self.stats.refused += 1;
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        self.stats.refused += 1;
                    }
                    tracing::warn!(error = %e, paid, "title work has no backend queue; its value writes were paid on the CPU");
                    return;
                }
            },
        };
        let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
        let ours = self.back.next(&self.host, queue);
        let track_epoch = self.budget.limit > 0 || super::frame_depth::frame_depth() >= 2;
        let epoch_sig = if track_epoch {
            let entry = match self.queue_fences.entry(queue) {
                std::collections::hash_map::Entry::Occupied(e) => Some(e.into_mut()),
                std::collections::hash_map::Entry::Vacant(e) => self
                    .host
                    .backend
                    .create_fence(0)
                    .ok()
                    .map(|f| e.insert((Rc::new(f), 0))),
            };
            entry.map(|(f, v)| {
                *v += 1;
                (f.clone(), *v)
            })
        } else {
            None
        };
        let mut signals: Vec<(&B::Fence, u64)> = ours.iter().map(|(f, v)| (&**f, *v)).collect();
        if let Some((f, v)) = &epoch_sig {
            signals.push((&**f, *v));
        }
        let gpu_waits = self.pending_gpu_waits.remove(&queue).unwrap_or_default();
        let wait_refs: Vec<(&Rc<B::Fence>, u64)> =
            gpu_waits.iter().map(|(f, v)| (f, *v)).collect();
        #[cfg(target_os = "macos")]
        let heap_starts = {
            super::exec::note_check_queue(queue);
            let starts = list_heap_starts(&refs);
            super::exec::note_remirror_heaps(&starts);
            starts
        };
        #[cfg(not(target_os = "macos"))]
        let heap_starts: Vec<u64> = Vec::new();
        let _ = &heap_starts;
        // Remirror order covers heap tables inside execute; residency is only around make_resident.
        #[cfg(target_os = "macos")]
        let ok = if super::exec::title_free() {
            super::exec::with_remirror_order(&heap_starts, || {
                self.host.execute(&q, &refs, &wait_refs, &signals)
            })
        } else {
            self.host.execute(&q, &refs, &wait_refs, &signals)
        };
        #[cfg(not(target_os = "macos"))]
        let ok = self.host.execute(&q, &refs, &wait_refs, &signals);
        let ok = match ok {
            Err(e) => {
                #[cfg(target_os = "macos")]
                if super::exec::title_free() {
                    super::exec::note_refused();
                } else {
                    self.stats.refused += 1;
                }
                #[cfg(not(target_os = "macos"))]
                {
                    self.stats.refused += 1;
                }
                tracing::warn!(error = %e, "a piece of title work was refused");
                if let Some((f, v)) = &epoch_sig {
                    self.host.backend.signal(f, *v);
                }
                false
            }
            Ok(()) => true,
        };
        #[cfg(target_os = "macos")]
        super::exec::clear_check_queue();
        if ok {
            if let Some((f, v)) = &epoch_sig {
                #[cfg(target_os = "macos")]
                if super::exec::title_free() {
                    super::exec::with_pending_writes_order(|| {
                        for list in &lists {
                            for &(addr, written, bytes) in &list.value_writes {
                                self.pending_writes.entry(addr).or_default().push((
                                    f.clone(),
                                    *v,
                                    written,
                                    bytes,
                                ));
                            }
                        }
                    });
                } else {
                    for list in &lists {
                        for &(addr, written, bytes) in &list.value_writes {
                            self.pending_writes.entry(addr).or_default().push((
                                f.clone(),
                                *v,
                                written,
                                bytes,
                            ));
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                for list in &lists {
                    for &(addr, written, bytes) in &list.value_writes {
                        self.pending_writes.entry(addr).or_default().push((
                            f.clone(),
                            *v,
                            written,
                            bytes,
                        ));
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        if super::exec::title_free() {
            super::exec::note_gpu_epoch();
        } else {
            self.gpu_epoch += 1;
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.gpu_epoch += 1;
        }
        self.back.submitted(&self.host, ours);
    }

    /// Shared by pump and split COMMIT.
    fn signal_held(&mut self, n: usize, value: u64) -> bool {
        match self.actions.get(&n) {
            Some(QueuedAction::Signal(q, f, signal_value)) => {
                let q = q.clone();
                let f = f.clone();
                let signal_value = *signal_value;
                if let Err(e) = self.host.execute(&q, &[], &[], &[(&*f, signal_value)]) {
                    tracing::warn!(error = %e, "a held fence signal was not queued; retaining it for retry");
                    return false;
                }
                #[cfg(target_os = "macos")]
                super::exec::note_flag_off_signal(n, value);
                for r in self.requested.values_mut() {
                    if r.action == n {
                        r.submitted = true;
                    }
                }
            }
            Some(QueuedAction::Present(queue, surface, planes)) => {
                let queue = queue.clone();
                let surface = surface.clone();
                let planes = planes.clone();
                let plane_refs: Vec<&B::Texture> = planes.iter().map(|t| &**t).collect();
                match self.host.backend.try_present(&queue, &surface, &plane_refs) {
                    Ok(false) => return false,
                    Ok(true) => {}
                    Err(e) => tracing::warn!(error = %e, "a held present was not queued"),
                }
            }
            Some(QueuedAction::Unmade(..)) => return false,
            None => {}
        }
        self.actions.remove(&n);
        true
    }

    /// One Held drain: `max_pieces` / `flush_each` control the feed pipeline.
    fn pump_held(&mut self, only: Option<usize>, max_pieces: Option<u32>, flush_each: bool) -> bool {
        // `World` callbacks need exclusive field access; route pieces through raw `self`.
        let title = self as *mut Self;
        let memory = self.host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        let fence = |f: usize| {
            // SAFETY: `self` is borrowed only for this closure; `pump` does not re-enter Title.
            let waiting = unsafe { &(*title).waiting };
            let host = unsafe { &(*title).host };
            waiting
                .get(&f)
                .map_or(0, |fence| host.backend.completed(fence))
        };
        let mut run = |queue: usize, lists: Vec<Rc<NativeList<B>>>| {
            // SAFETY: `held.pump` calls `run` only while `self` is otherwise unused.
            unsafe { &mut *title }.execute_held_piece(queue, lists);
        };
        let mut signal = |n: usize, value: u64| {
            // SAFETY: same as `run`.
            unsafe { &mut *title }.signal_held(n, value)
        };
        let done = match only {
            Some(q) => self.held.pump_queue(
                q,
                &mut World {
                    read: &read,
                    fence: &fence,
                    run: &mut run,
                    signal: &mut signal,
                    flush_each_segment: flush_each,
                    max_pieces,
                },
            ),
            None => self.held.pump(&mut World {
                read: &read,
                fence: &fence,
                run: &mut run,
                signal: &mut signal,
                flush_each_segment: flush_each,
                max_pieces,
            }),
        };
        #[cfg(target_os = "macos")]
        if super::exec::title_free() {
            super::exec::note_waited(done.waited.len() as u64);
        } else {
            self.stats.waited += done.waited.len() as u64;
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.stats.waited += done.waited.len() as u64;
        }
        let retired = done.retired_waits.len();
        for token in done.retired_waits {
            #[cfg(target_os = "macos")]
            super::exec::note_flag_off_retire(token);
            self.waiting.remove(&token);
        }
        done.advanced || done.pieces > 0 || retired > 0
    }

    /// The backend queue of each title queue made so far.
    pub fn backend_queues(&self) -> impl Iterator<Item = (usize, &B::Queue)> {
        self.queues.iter().map(|(k, q)| (*k, &**q))
    }

    /// Queues whose head has been held longer than `limit`: a line each, with the waits that do
    /// not hold, and for incomplete fence signals the producing queue/action and whether it has
    /// been submitted to the GPU yet.
    pub fn stuck(&self, limit: std::time::Duration) -> Vec<String> {
        let mut out: Vec<String> = self
            .requested
            .iter()
            .filter_map(|(k, r)| {
                let f = self.fences.get(k)?;
                let done = self.host.backend.completed(f);
                if done >= r.want || r.since.elapsed() < limit {
                    return None;
                }
                let phase = if r.submitted {
                    "submitted (GPU signal incomplete)"
                } else {
                    "still held (not submitted)"
                };
                let mut line = format!(
                    "fence {k:#x}: signal of {} requested {:.1?} ago, GPU at {done}; \
                     producer queue {:#x} action #{} {phase}",
                    r.want,
                    r.since.elapsed(),
                    r.queue,
                    r.action
                );
                #[cfg(target_os = "macos")]
                if let Some(f) = self.fences.get(k) {
                    let ptr = Rc::as_ptr(f) as usize;
                    if let Some((serial, label)) = victory_metal::gfx::fence_cb_of(ptr, r.want) {
                        line.push_str(&format!("; cb#{serial} {label}"));
                    }
                }
                Some(line)
            })
            .collect();
        let memory = self.host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        out.extend(self
            .held
            .blocked(&read)
            .into_iter()
            .filter(|(.., since, _)| *since >= limit)
            .map(|(q, items, since, unmet)| {
                let waits: Vec<String> = unmet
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
                let head = self.held.head_kind(q).unwrap_or("?");
                format!(
                    "queue {q:#x}: {items} held, head {head} for {since:.1?}, waits {waits:?}"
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
            self.actions.insert(n, QueuedAction::Present(q, surface.clone(), tex));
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

    /// Signals held without a backend queue or fence ([`QueuedAction::Unmade`]) become ordinary
    /// Signals once both can be made (#532).
    fn make_unmade_signals(&mut self) {
        if self.unmade == 0 {
            return;
        }
        let unmade: Vec<(usize, usize, usize, u64, u64)> = self
            .actions
            .iter()
            .filter_map(|(&n, a)| match a {
                QueuedAction::Unmade(q, f, initial, value) => Some((n, *q, *f, *initial, *value)),
                _ => None,
            })
            .collect();
        for (n, queue, fence, initial, value) in unmade {
            if let (Ok(q), Ok(f)) = (self.queue(queue), self.fence(fence, initial)) {
                self.actions.insert(n, QueuedAction::Signal(q, f, value));
                self.unmade -= 1;
            }
        }
    }

    /// Makes sure title queue `key` has a backend queue before work is held for it.
    pub fn ensure_queue(&mut self, key: usize) -> Result<(), String> {
        self.queue(key).map(|_| ())
    }
}

#[cfg(target_os = "macos")]
impl Title<victory_metal::metal::Metal> {
    /// Immutable fence + memory-wait values for TITLE-free TRANSLATE (built under TITLE).
    pub(crate) fn bake_translate_snap(
        &self,
        fifos: &[&crate::hold::Fifo<Rc<NativeList<victory_metal::metal::Metal>>>],
    ) -> TranslateSnap {
        use victory_backend::backend::ComputeBackend;
        use crate::hold::Item;
        let memory = self.host.memory();
        let mut values: HashMap<(u64, u8), Option<u64>> = HashMap::new();
        for fifo in fifos {
            for (item, ..) in fifo.iter() {
                if let Item::Segment(_, waits) = item {
                    for w in waits {
                        values
                            .entry((w.address, w.bytes))
                            .or_insert_with(|| read_title(&memory, w.address, w.bytes));
                    }
                }
            }
        }
        let fence_done: HashMap<usize, u64> = self
            .waiting
            .iter()
            .map(|(&token, f)| (token, self.host.backend.completed(f)))
            .collect();
        TranslateSnap { values, fence_done }
    }

    /// Serial TRANSLATE under TITLE: live pool/fence reads (flag-off pump decisions).
    pub(crate) fn translate_live(
        &self,
        queue: usize,
        fifo: &mut crate::hold::Fifo<Rc<NativeList<victory_metal::metal::Metal>>>,
    ) -> Vec<super::exec::Effect> {
        use victory_backend::backend::ComputeBackend;
        let memory = self.host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        let fence = |token: usize| {
            self.waiting
                .get(&token)
                .map_or(0, |f| self.host.backend.completed(f))
        };
        super::exec::translate_queue_fifo(queue, fifo, &read, &fence)
    }

    /// TRANSLATE using an immutable snap (no live PoolTable / fence reads).
    pub(crate) fn translate_with_snap(
        queue: usize,
        fifo: &mut crate::hold::Fifo<Rc<NativeList<victory_metal::metal::Metal>>>,
        snap: &TranslateSnap,
    ) -> Vec<super::exec::Effect> {
        let read = |address: u64, bytes: u8| {
            snap.values
                .get(&(address, bytes))
                .copied()
                .flatten()
        };
        let fence = |token: usize| snap.fence_done.get(&token).copied().unwrap_or(0);
        super::exec::translate_queue_fifo(queue, fifo, &read, &fence)
    }

    /// Same promote as serial `pump` (call while work is still in `held`, before take).
    #[cfg(target_os = "macos")]
    pub(crate) fn promote_waits_for_split(&mut self) {
        self.promote_waits();
    }

    /// COMMIT: same piece/signal path as serial `pump_held` (epoch/copy-back/pending_writes).
    /// Failed Signal/Present is re-queued at `remainder`'s front (shared [`hold::signal_leaves_queue`] rule).
    pub(crate) fn commit_effects(
        &mut self,
        effects: &[super::exec::Effect],
        remainder: &mut crate::hold::Fifo<Rc<NativeList<victory_metal::metal::Metal>>>,
    ) {
        use super::exec::Effect;
        use crate::hold::{self, Item};
        let needs_prep = effects.iter().any(|e| {
            matches!(e, Effect::ExecutePiece { lists, .. } if !lists.is_empty())
        });
        if needs_prep {
            self.host.prep_split_commit();
        }
        let mut apply = || {
            let mut i = 0;
            while i < effects.len() {
                match &effects[i] {
                    Effect::ExecutePiece { queue, lists } => {
                        self.execute_held_piece(*queue, lists.clone());
                        i += 1;
                    }
                    Effect::Signal { token, value } => {
                        if !hold::signal_leaves_queue(self.signal_held(*token, *value)) {
                            // Re-queue this Signal and every later effect (serial pump stops here).
                            for effect in effects[i..].iter().rev() {
                                match effect {
                                    Effect::Signal { token, value } => {
                                        hold::requeue_signal_front(remainder, *token, *value);
                                    }
                                    Effect::RetireWait { token } => {
                                        remainder.push_front((
                                            Item::FenceWait(*token, 0),
                                            std::time::Instant::now(),
                                            true,
                                        ));
                                    }
                                    Effect::ExecutePiece { lists, .. } => {
                                        for list in lists.iter().rev() {
                                            remainder.push_front((
                                                Item::Segment(list.clone(), Vec::new()),
                                                std::time::Instant::now(),
                                                true,
                                            ));
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        i += 1;
                    }
                    Effect::RetireWait { token } => {
                        self.waiting.remove(token);
                        i += 1;
                    }
                }
            }
        };
        if needs_prep {
            super::exec::with_split_commit_prep(apply);
        } else {
            apply();
        }
    }

    /// Flag-off drain used by `split-check`: `promote_waits` + `pump` (records via note_flag_off_*).
    #[cfg(target_os = "macos")]
    pub(crate) fn pump_flag_off_for_check(&mut self) -> bool {
        self.pump()
    }

    /// Held FIFO shapes for split-check queue compares.
    #[cfg(target_os = "macos")]
    pub(crate) fn held_queue_shapes(&self) -> Vec<(usize, Vec<crate::hold::ItemShape>)> {
        self.held.queue_shapes()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn pending_len(&self, queue: usize) -> usize {
        self.held.pending_len(queue)
    }
}

/// Immutable wait oracle for TITLE-free TRANSLATE (no live PoolTable pointer).
#[cfg(target_os = "macos")]
#[derive(Clone, Debug, Default)]
pub(crate) struct TranslateSnap {
    /// `(address, bytes) →` value read under TITLE when the snap was baked.
    pub(crate) values: HashMap<(u64, u8), Option<u64>>,
    pub(crate) fence_done: HashMap<usize, u64>,
}

fn list_heap_starts<B: GraphicsBackend>(lists: &[&NativeList<B>]) -> Vec<u64> {
    let mut starts = Vec::new();
    for list in lists {
        for cmd in &list.cmds {
            let root = match cmd {
                Cmd::Dispatch { root, .. } | Cmd::Draw { root, .. } => root,
                _ => continue,
            };
            for r in root.iter().flatten() {
                if let Root::Table(h, _) = r {
                    if !starts.contains(&h.start) {
                        starts.push(h.start);
                    }
                }
            }
        }
    }
    starts
}

/// Whether an in-flight bottom-of-pipe write satisfies a title memory wait (for GPU promote).
fn write_satisfies_wait(written: u64, bytes: u8, w: &ValueWait) -> bool {
    const EQUAL: u32 = 3;
    const GREATER_EQUAL: u32 = 7;
    if bytes != w.bytes || (w.comparison != EQUAL && w.comparison != GREATER_EQUAL) {
        return false;
    }
    let got = written & w.mask;
    let want = w.reference & w.mask;
    match w.comparison {
        EQUAL => got == want,
        GREATER_EQUAL => got >= want,
        _ => false,
    }
}

/// The value a wait tests: from the pool when the address lies in one, else read from the
/// process's own memory (which may fault-free fail: the read is checked by the kernel).
pub(super) fn read_title(memory: &PoolTable, address: u64, bytes: u8) -> Option<u64> {
    let n = usize::from(bytes.min(8));
    let at = match memory.resolve(address, n as u64) {
        Some((_, p)) => p,
        None => address as *const u8,
    };
    let mut v = [0u8; 8];
    crate::native::safe_read(at, &mut v[..n]).then(|| u64::from_le_bytes(v))
}

#[cfg(test)]
mod promote_match_tests {
    use super::*;

    fn wait(comparison: u32, reference: u64) -> ValueWait {
        ValueWait {
            address: 0x100,
            bytes: 4,
            comparison,
            reference,
            mask: 0xffff_ffff,
        }
    }

    #[test]
    fn greater_equal_frame_word_matches_an_in_flight_write() {
        const GE: u32 = 7;
        assert!(write_satisfies_wait(7, 4, &wait(GE, 7)));
        assert!(write_satisfies_wait(8, 4, &wait(GE, 7)));
        assert!(!write_satisfies_wait(6, 4, &wait(GE, 7)));
        assert!(!write_satisfies_wait(7, 8, &wait(GE, 7)));
    }

    #[test]
    fn equal_wait_still_requires_an_exact_value() {
        const EQ: u32 = 3;
        assert!(write_satisfies_wait(7, 4, &wait(EQ, 7)));
        assert!(!write_satisfies_wait(8, 4, &wait(EQ, 7)));
    }
}

#[cfg(all(test, target_os = "macos"))]
mod scheduling_tests {
    use super::*;
    use victory_backend::backend::ComputeBackend;
    use victory_metal::metal::Metal;

    #[test]
    fn signalling_a_fence_releases_all_its_queued_wait_tokens() {
        let Ok(metal) = Metal::new() else {
            eprintln!("skipping fence test: no Metal device");
            return;
        };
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
        let Ok(metal) = Metal::new() else { return };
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
        let Ok(metal) = Metal::new() else { return };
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

    #[test]
    fn depth_two_promotes_committed_fence_wait_off_the_cpu() {
        let Ok(metal) = Metal::new() else { return };
        let _depth = crate::native::frame_depth::force_frame_depth(2);
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        let producer = title.queue(1).unwrap();
        title.ensure_queue(2).unwrap();
        // Stall producer on Metal so Signal(20)=7 is submitted but not completed.
        let gate = title.fence(10, 0).unwrap();
        title.host.execute(&producer, &[], &[(&gate, 1)], &[]).unwrap();
        title.signal_queue(1, 20, 0, 7);
        title.wait_queue(2, 20, 0, 7);
        let fence20 = title.fence(20, 0).unwrap();
        assert!(
            title.host.backend.completed(&fence20) < 7,
            "producer still gated; fence 20 incomplete"
        );
        assert!(
            !title.held.holds_work(2),
            "depth 2 must promote the waiter off the CPU while the producer is in flight"
        );
        title.host.backend.signal(&gate, 1);
        let start = std::time::Instant::now();
        while title.host.backend.completed(&fence20) < 7
            && start.elapsed() < std::time::Duration::from_secs(3)
        {
            title.pump();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(title.host.backend.completed(&fence20) >= 7);
    }

    #[test]
    fn stuck_names_the_producing_queue_and_action_for_an_incomplete_fence() {
        let Ok(metal) = Metal::new() else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        title.ensure_queue(1).unwrap();
        title.ensure_queue(2).unwrap();
        // Hold the producer queue behind a fence wait so its Signal stays unsubmitted.
        title.wait_queue(1, 99, 0, 1);
        title.signal_queue(1, 20, 0, 7);
        title.wait_queue(2, 20, 0, 7);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let lines = title.stuck(std::time::Duration::from_millis(10));
        let fence = lines.iter().find(|l| l.contains("fence 0x14:")).expect("{lines:?}");
        assert!(fence.contains("producer queue 0x1"), "{fence}");
        assert!(fence.contains("still held"), "{fence}");
        let queue = lines.iter().find(|l| l.contains("queue 0x2:")).expect("{lines:?}");
        assert!(queue.contains("head fence_wait"), "{queue}");
    }
}

#[cfg(all(test, target_os = "macos"))]
mod timer_cpu_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use victory_backend::backend::ComputeBackend;

    #[test]
    fn timer_obligations_survive_holds_and_unsignalled_fences() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        assert!(!t.timer_needed());
        t.signal_queue(1, 2, 0, 3);
        assert!(t.timer_needed(), "submission is not completion");
        t.completed();
        assert!(t.timer_needed());
        let f = t.fence(2, 0).unwrap();
        t.host.backend.signal(&f, 3);
        assert_eq!(t.completed(), vec![(2, 3)]);
        assert!(!t.timer_needed());
        t.wait_queue(1, 2, 0, 4);
        assert!(t.timer_needed(), "memory/fence waits must keep polling");
        assert!(!t.pump(), "fence wait still blocks");
        t.host.backend.signal(&f, 4);
        assert!(t.pump(), "GPU/CPU completion unblocks the wait");
        t.completed();
        assert!(!t.timer_needed());
        t.signal_queue(1, 3, 0, 1);
        assert!(t.timer_needed());
        t.forget_fence(3);
        assert!(!t.timer_needed());
    }

    #[test]
    fn an_imminent_submit_only_defers_one_timer_pump() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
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
    }
}
