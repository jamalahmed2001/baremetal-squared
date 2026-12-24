//! The seam baremetal-gpu's `host.rs` / `queue.rs` / `fence.rs` would call instead of D3D12, first
//! slice: queues, fences, compute pipelines from DXIL, compute dispatch over title memory.
//!
//! Platform neutral on purpose (no Metal types), so the D3D12 host can implement it too and the
//! title-facing objects (`queue.rs`, `fence.rs`, `hold.rs`) stay as they are. One submission is one
//! `ExecuteCommandLists` worth of work: waits, then dispatches in order, then signals. Nothing in it
//! waits for the GPU; completion is observed through fences.

/// How a dispatch's top-level argument buffer is laid out: root constants inline, root SRV/UAV/CBV
/// as 64-bit GPU addresses, in root-parameter order (what `IRCompiler` makes of a root signature).
#[derive(Default, Clone, Debug)]
pub struct RootArgs(pub Vec<u8>);

impl RootArgs {
    pub fn constants(mut self, words: &[u32]) -> Self {
        self.0.reserve(words.len() * 4);
        words.iter().for_each(|w| self.0.extend_from_slice(&w.to_le_bytes()));
        self
    }

    /// Appends `dwords` zeroed root-constant dwords and returns their byte offset, for a caller
    /// that writes them in place with [`Self::set_dword`] (no scratch vector, no second copy).
    pub fn zeroed_dwords(&mut self, dwords: usize) -> usize {
        let at = self.0.len();
        self.0.resize(at + dwords * 4, 0);
        at
    }

    /// Writes dword `index` of the block [`Self::zeroed_dwords`] put at byte offset `at`.
    /// Panics if `index` lies past the end of the arguments.
    pub fn set_dword(&mut self, at: usize, index: usize, value: u32) {
        let from = at + index * 4;
        self.0[from..from + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// A root view (SRV, UAV or CBV): a GPU address, 8-byte aligned.
    pub fn address(mut self, gpu: u64) -> Self {
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        self.0.extend(gpu.to_le_bytes());
        self
    }
}

/// One root parameter of a [`RootLayout`]: what a translated shader declares at a register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootParam {
    /// `dwords` root constants at `b<register>` of `space`: inline in the argument buffer.
    Constants { register: u32, space: u32, dwords: u32 },
    /// A root CBV (`b`), SRV (`t`) or UAV (`u`): a 64-bit GPU address in the argument buffer.
    Cbv { register: u32, space: u32 },
    Srv { register: u32, space: u32 },
    Uav { register: u32, space: u32 },
}

/// The root signature of translated shaders, which carry none: parameters in the order
/// [`RootArgs`] is filled in, descriptor heaps indexed directly. Without one a backend takes the
/// signature the shader itself embeds (DXIL compiled by dxc), or its own default layout.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RootLayout {
    pub params: Vec<RootParam>,
    /// The shader reads the memory of a raw buffer view out of range as 0 and drops its writes
    /// (`D3D12` hardware does; Metal needs the converter told).
    pub bounds_checked: bool,
    /// Static samplers, `s<n>` at position n in space 0: the words of a
    /// `D3D12_STATIC_SAMPLER_DESC` up to `MaxLOD` (filter, address U, V, W, LOD bias as f32 bits,
    /// anisotropy, comparison, border, minimum and maximum LOD as f32 bits).
    pub static_samplers: Vec<[u32; 10]>,
    /// Hardware RayQuery path (`BAREMETAL_HW_RT=1`): encoder patches a TLAS `gpuResourceID` and
    /// names the structure for residency.
    pub uses_hw_rt: bool,
    /// Byte offset of [`baremetal_shader::emit::USER_HW_RT_TLAS`] in the root argument block.
    pub tlas_root_offset: Option<u32>,
    /// Console shader container BLAKE3 prefix (first 8 bytes, big-endian `u64` / 16-hex) for
    /// per-shader MSC bounds-check allowlisting (`BAREMETAL_BOUNDS_SHADERS`).
    pub shader_hash: Option<u64>,
}

/// Stage bit in [`HeapAccess::all_stages`] for compute, vertex, or mesh shaders.
pub const STAGE_FIRST: u8 = 1;
/// Stage bit in [`HeapAccess::all_stages`] for fragment shaders.
pub const STAGE_FRAGMENT: u8 = 2;

/// Bindless write-domain mask bits for [`HeapAccess::heap_write_mask`].
/// Bit 0 = buffers (raw/structured/typed/CBV/unknown), bit 1 = textures.
pub const HEAP_WRITE_BUFFERS: u8 = 1;
pub const HEAP_WRITE_TEXTURES: u8 = 2;
pub const HEAP_WRITE_BOTH: u8 = HEAP_WRITE_BUFFERS | HEAP_WRITE_TEXTURES;

/// A contiguous `[start, end)` range of entries in `Heaps::resource` that a translated shader stage
/// may dereference (`writes`: through an unordered-access view; `fragment`: fragment stage on a
/// render pass, ignored on compute).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapRange {
    pub start: usize,
    pub end: usize,
    pub writes: bool,
    pub fragment: bool,
    /// The legacy span of all pool-pair entries, used for residency and conservative ordering.
    pub pool_pairs: bool,
}

/// Which entries of `Heaps::resource` a draw or dispatch may reach when residency sets are off.
#[derive(Clone, Copy, Debug)]
pub struct HeapAccess<'a> {
    /// Stage mask (`STAGE_FIRST`, `STAGE_FRAGMENT`) of stages that index `Heaps::resource` without
    /// a static bound (bindless `ResourceDescriptorHeap`, dynamic table offset, or untranslated
    /// DXIL); `0` when every stage is bounded by `ranges`.
    pub all_stages: u8,
    /// Whether any stage in `all_stages` may write through an unbounded unordered-access view.
    pub all_writes: bool,
    /// Bindless write domain mask when `all_writes` is true (`HEAP_WRITE_BUFFERS` = 1,
    /// `HEAP_WRITE_TEXTURES` = 2, `HEAP_WRITE_BOTH` = 3). Defaults to `HEAP_WRITE_BOTH`
    /// (fail-closed) when unproved so buffer-only bindless writes never poison texture barriers
    /// and texture-only bindless writes never poison buffer intervals.
    pub heap_write_mask: u8,
    /// Statically bounded entry ranges accessed by the command's stages.
    pub ranges: &'a [HeapRange],
    /// Every bounded heap access resolved to a range during submit preparation.
    pub ranges_complete: bool,
    /// This command can access GPU-translated descriptor slots.
    pub guest_descriptors: bool,
    /// The compute shader is known to use only buffers and samplers, even at dynamic heap indices.
    pub buffer_only: bool,
    /// This compute stage may write to a texture (texture/typed UAV or unproved handle).
    pub writes_textures: bool,
    /// Typed-buffer reads need AGX texture-L1 invalidation (`srt54558 #211`); fail-closed `true`.
    pub reads_typed_buffers: bool,
    /// Whether any unbounded descriptor-heap access in `all_stages` may reach a typed-buffer view
    /// (`false` when bindless indexing only hits raw/structured buffers and all typed-buffer views
    /// are statically bounded in `ranges`). Fail-closed `true`.
    pub unbounded_typed_buffers: bool,
    /// Whether any unbounded stage in `all_stages` may access buffer descriptors (false for
    /// texture-only bindless reads, allowing sound buffer RAW hazard elision).
    pub unbounded_buffers: bool,
    /// Whether any unbounded stage in `all_stages` may access texture descriptors (false when
    /// only buffer descriptors are bindless-indexed and texture SRVs are statically bounded).
    pub unbounded_textures: bool,
    /// Whether the title's pool table currently has any VA aliases (two title VAs mapping the
    /// same physical pool page).
    pub va_aliases: bool,
    /// Whether `Dispatch::resources` contains any writable or untracked root buffer (as opposed to
    /// immutable host tables like `memory_table`/`view_strides`/`view_addresses` or tracked root
    /// CBVs in `root_cbv_reads`).
    pub untracked_resources: bool,
    /// Whether `Dispatch::resources` contains any writable untracked root buffer (root `View::Uav`,
    /// `atomic_locks` lock words, or unknown root views without a binding — excluding read-only
    /// root `View::Srv` and tracked root `View::Cbv`).
    pub untracked_writes: bool,
    /// Root CBV `(gpu_address, max_len)` read ranges bound directly via root descriptors.
    pub root_cbv_reads: &'a [(u64, u64)],
}

impl HeapAccess<'_> {
    /// Whether this command may write through an unbounded buffer descriptor-heap UAV.
    #[inline]
    pub const fn unbounded_buffer_writes(&self) -> bool {
        self.all_writes && (self.heap_write_mask & HEAP_WRITE_BUFFERS) != 0
    }

    /// Whether this command may write through an unbounded texture/typed descriptor-heap UAV.
    #[inline]
    pub const fn unbounded_texture_writes(&self) -> bool {
        self.all_writes && (self.heap_write_mask & HEAP_WRITE_TEXTURES) != 0
    }
}

impl Default for HeapAccess<'_> {
    fn default() -> Self {
        HeapAccess {
            all_stages: STAGE_FIRST | STAGE_FRAGMENT,
            all_writes: true,
            heap_write_mask: HEAP_WRITE_BOTH,
            ranges: &[],
            ranges_complete: false,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: true,
            reads_typed_buffers: true,
            unbounded_typed_buffers: true,
            unbounded_buffers: true,
            unbounded_textures: true,
            va_aliases: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }
}

/// A recorded title barrier may be elided if the backend can prove independence. A required
/// boundary (such as an implicit list boundary) takes precedence when several markers coalesce.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum BarrierBefore {
    #[default]
    None,
    /// Title-recorded buffer-only barrier (`BUFFER_GROUP`): orders buffers without texture cache flush
    /// when adjacent waves do not touch texture/typed-buffer aliases.
    TitleBuffers,
    Title,
    Required,
    /// Title-recorded aliasing barrier (`D3D12_RESOURCE_BARRIER_TYPE_ALIASING` or discard):
    /// ordered above `Required` so coalescing never drops the pass-wide aliasing fail-closed signal.
    Aliasing,
}

impl BarrierBefore {
    pub fn is_set(self) -> bool {
        self != Self::None
    }

    pub fn is_title(self) -> bool {
        matches!(self, Self::TitleBuffers | Self::Title)
    }
}

/// One `Dispatch` call: the pipeline, its root arguments, the memory it touches (for residency),
/// and the group counts and sizes.
pub struct Dispatch<'a, B: ComputeBackend + ?Sized> {
    pub pipeline: &'a B::Pipeline,
    pub root: RootArgs,
    /// Every title buffer the shader reaches through `root` (heap-referenced resources are made
    /// resident by the heaps themselves).
    pub resources: Vec<&'a B::Buffer>,
    pub heaps: Heaps<'a, B>,
    pub heap_access: HeapAccess<'a>,
    /// Bound root-view heap slots and their write flags, when every pool-pair index is known.
    pub root_heap_views: Option<Vec<(usize, bool)>>,
    pub groups: [usize; 3],
    pub threads_per_group: [usize; 3],
    /// `ExecuteIndirect`: the group counts are read on the GPU from this title address (three
    /// words) instead of `groups`. A record that asks for more than 2^22 groups in all
    /// dispatches nothing.
    pub indirect: Option<(&'a B::Buffer, *const u8)>,
    /// `ExecuteIndirect` with a count buffer: the count's title address and this record's index.
    /// The record runs only if the index is below the count, which the GPU reads when it runs.
    pub count: Option<(&'a B::Buffer, *const u8, u32)>,
    /// Whether the title recorded a barrier or pipeline sync since the previous dispatch of this
    /// pass, or the host placed an implicit list boundary here.
    pub barrier_before: BarrierBefore,
}

/// Per-submission side table mapping `&Dispatch` pointers to exact `(start, end)` title-VA byte
/// intervals from D3D12 enhanced `BUFFER_GROUP` barriers (`BarrierBefore::TitleBuffers`).
///
/// Installed via [`TitleBarrierTargetsGuard`] around `GraphicsBackend::submit_passes` on the
/// submitting thread and queried synchronously during compute-hazard planning before any async
/// encode workers start. Keeping this out-of-band avoids bloating [`Dispatch`] for non-targeted
/// dispatches and preserves compatibility with existing `Dispatch { .. }` literals.
#[derive(Default)]
pub struct TitleBarrierTargets {
    /// Sorted by `dispatch_ptr`: `(dispatch_ptr, start_idx, end_idx)` into `intervals`.
    entries: Vec<(usize, u32, u32)>,
    /// Flat slab of `(start_va, end_va)` byte intervals referenced by `entries`.
    intervals: Vec<(u64, u64)>,
}

impl TitleBarrierTargets {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.intervals.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Associates `dispatch_ptr` (`std::ptr::from_ref(d) as usize`) with exact `(start, end)` VA
    /// byte intervals. Call [`Self::finish`] before lookup (done automatically by
    /// [`TitleBarrierTargetsGuard::enter`]).
    pub fn push(&mut self, dispatch_ptr: usize, targets: &[(u64, u64)]) {
        if targets.is_empty() {
            return;
        }
        let Ok(start) = u32::try_from(self.intervals.len()) else {
            return;
        };
        let Ok(end) = u32::try_from(self.intervals.len().saturating_add(targets.len())) else {
            return;
        };
        self.intervals.extend_from_slice(targets);
        self.entries.push((dispatch_ptr, start, end));
    }

    pub fn finish(&mut self) {
        if self.entries.windows(2).any(|w| w[0].0 > w[1].0) {
            self.entries.sort_unstable_by_key(|&(ptr, _, _)| ptr);
        }
    }

    #[inline]
    fn get(&self, dispatch_ptr: usize) -> Option<&[(u64, u64)]> {
        let idx = self
            .entries
            .binary_search_by_key(&dispatch_ptr, |&(ptr, _, _)| ptr)
            .ok()?;
        let (_, start, end) = self.entries[idx];
        self.intervals.get(start as usize..end as usize)
    }
}

std::thread_local! {
    static ACTIVE_TITLE_BARRIER_TARGETS: std::cell::RefCell<TitleBarrierTargets> =
        std::cell::RefCell::new(TitleBarrierTargets::default());
}

/// RAII guard installing a [`TitleBarrierTargets`] table on the current thread for one
/// `submit_passes` call (restores any outer table on drop, including unwind).
pub struct TitleBarrierTargetsGuard {
    prev: TitleBarrierTargets,
}

impl TitleBarrierTargetsGuard {
    pub fn enter(mut targets: TitleBarrierTargets) -> Self {
        targets.finish();
        let prev = ACTIVE_TITLE_BARRIER_TARGETS
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), targets));
        Self { prev }
    }

    /// Restores the outer table and returns the installed table so callers can recycle capacity.
    pub fn into_inner(mut self) -> TitleBarrierTargets {
        let prev = std::mem::take(&mut self.prev);
        let current = ACTIVE_TITLE_BARRIER_TARGETS
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), prev));
        std::mem::forget(self);
        current
    }
}

impl Drop for TitleBarrierTargetsGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        ACTIVE_TITLE_BARRIER_TARGETS.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Invokes `f` with the targeted `(start, end)` title-VA byte intervals registered for
/// `dispatch_ptr` on this thread, if any.
#[inline]
pub fn with_title_barrier_targets<R>(
    dispatch_ptr: usize,
    f: impl FnOnce(Option<&[(u64, u64)]>) -> R,
) -> R {
    ACTIVE_TITLE_BARRIER_TARGETS.with(|cell| {
        let table = cell.borrow();
        if table.is_empty() {
            f(None)
        } else {
            f(table.get(dispatch_ptr))
        }
    })
}

/// The descriptor heaps a draw or dispatch binds (`SetDescriptorHeaps`): slot 0 and slot 1.
pub struct Heaps<'a, B: ComputeBackend + ?Sized> {
    pub resource: Option<&'a B::Heap>,
    pub sampler: Option<&'a B::Heap>,
}

impl<B: ComputeBackend + ?Sized> Default for Heaps<'_, B> {
    fn default() -> Self {
        Heaps {
            resource: None,
            sampler: None,
        }
    }
}

/// Work for one queue: wait for fence values, run dispatches in order, signal fence values.
pub struct Submission<'a, B: ComputeBackend + ?Sized> {
    pub waits: &'a [(&'a B::Fence, u64)],
    pub dispatches: &'a [Dispatch<'a, B>],
    pub signals: &'a [(&'a B::Fence, u64)],
}

pub trait ComputeBackend {
    /// `ID3D12CommandQueue`.
    type Queue;
    /// `ID3D12Fence`: a 64-bit value that only rises.
    type Fence;
    /// A GPU-visible view of title memory (a pool, wrapped once).
    type Buffer;
    /// A compute pipeline state.
    type Pipeline;
    /// A descriptor heap (`ID3D12DescriptorHeap`): resource (CBV/SRV/UAV) or sampler.
    type Heap;

    fn create_queue(&self) -> Result<Self::Queue, String>;
    fn create_fence(&self, initial: u64) -> Result<Self::Fence, String>;
    /// Wrap `ptr..ptr+len` (page-aligned) without copying; it stays mapped while the buffer lives.
    fn wrap_title_memory(&self, ptr: *mut u8, len: usize) -> Result<Self::Buffer, String>;
    /// Like [`Self::wrap_title_memory`], for short-lived host-owned buffer memory: stays
    /// encoder-named rather than joining a queue residency set, and stores `true` into `released`
    /// once the backend and every command buffer, view, or heap referencing it have let go of the
    /// buffer. The caller keeps `ptr..ptr+len` mapped until `released` is `true` and submitted
    /// work has finished.
    fn wrap_title_memory_tracked(
        &self,
        ptr: *mut u8,
        len: usize,
        released: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Self::Buffer, String> {
        let buf = self.wrap_title_memory(ptr, len)?;
        released.store(true, std::sync::atomic::Ordering::Release);
        Ok(buf)
    }
    /// A buffer over `len` bytes (a multiple of 64 KiB) that no single mapping holds: zero-filled
    /// memory in which each piece `(at, src, n)` (64 KiB multiples) shows the `n` bytes mapped at
    /// `src`, the same physical pages and not a copy, at offset `at`. Returns the buffer and
    /// where the host maps its bytes; that mapping lives as long as the GPU uses the buffer. The
    /// pieces are the pages as they are mapped now: mapping something else at `src` later does
    /// not change what the buffer shows. For title ranges whose pages come from several pools
    /// (a title maps 64 KiB physical pages into its reservations in any order, and makes buffer
    /// views across them).
    fn wrap_title_span(&self, _len: usize, _pieces: &[(usize, *mut u8, usize)]) -> Result<(Self::Buffer, *mut u8), String> {
        Err("this backend wraps single mappings only".into())
    }
    /// Wrap a transient title-address alias `ptr..ptr+len` (page-aligned) without copying: unlike
    /// [`Self::wrap_title_memory`] for long-lived physical-page pools, aliases stay encoder-named
    /// instead of joining a queue residency set so each command buffer retains them directly.
    fn wrap_title_alias(&self, ptr: *mut u8, len: usize) -> Result<Self::Buffer, String> {
        self.wrap_title_memory(ptr, len)
    }
    /// The bytes of GPU memory the device holds for this process now, where the backend knows
    /// (Metal's `currentAllocatedSize`), for memory measurements.
    fn allocated_bytes(&self) -> u64 {
        0
    }
    /// A mark of the work submitted so far, for [`Self::work_done`]; `None` where the backend
    /// cannot tell when submitted work has finished (the caller then keeps its own bound).
    fn work_mark(&self) -> Option<u64> {
        None
    }
    /// Whether every piece of work submitted before `mark` ([`Self::work_mark`]) has finished on
    /// the GPU, completed or failed: what it read may be let go now.
    fn work_done(&self, _mark: u64) -> bool {
        true
    }
    /// Lets go of backend objects retained for command buffers that have since finished, so their
    /// deallocators can run even when no new submission is made.
    fn reclaim_completed(&self) {}
    /// Whether [`Self::note_fill`] keeps what it is told (`BAREMETAL_TRACE_GATE=1` on Metal).
    fn traces_fills(&self) -> bool {
        false
    }
    /// What the fill about to be encoded at pointer `at` writes (title address, pool or span and
    /// offset), for the report of a command buffer that fails.
    fn note_fill(&self, _at: *const u8, _what: String) {}
    /// A zeroed buffer of the host's own (`len` bytes) and where the CPU writes it. It lives
    /// while the caller or work submitted with it holds it: memory the GPU reads after the
    /// caller let go (a page table that was replaced) must not be the caller's to free.
    fn host_buffer(&self, len: usize) -> Result<(Self::Buffer, *mut u8), String>;
    /// Makes `buffers` resident for everything submitted to `queue` from now on, so that dispatches
    /// and draws need not name them one by one (Metal: an `MTLResidencySet` of the title's pools,
    /// made once, committed when a pool joins, added to each queue once). Idempotent; a buffer
    /// leaves the set when it is dropped. The default does nothing (the backend names buffers per
    /// dispatch).
    fn make_resident(&self, _queue: &Self::Queue, _buffers: &[&Self::Buffer]) -> Result<(), String> {
        Ok(())
    }
    /// The GPU address of a title address inside `buffer` (`gpu = title + delta`).
    fn gpu_address(&self, buffer: &Self::Buffer, title: *const u8) -> u64;
    /// DXIL container (`baremetal_shader::emit` output) to a compute pipeline.
    fn create_compute_pipeline(&self, dxil: &[u8]) -> Result<Self::Pipeline, String>;
    /// The same for DXIL without a root signature, laid out as `layout` says.
    fn create_compute_pipeline_with(
        &self,
        dxil: &[u8],
        layout: &RootLayout,
    ) -> Result<Self::Pipeline, String>;
    /// As the two above, waiting at most `wait` for the pipeline: `None` while it is still being
    /// made, and the same call later picks it up. The default makes it at once, however long.
    fn create_compute_pipeline_within(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        _wait: std::time::Duration,
    ) -> Result<Option<Self::Pipeline>, String> {
        match layout {
            Some(l) => self.create_compute_pipeline_with(dxil, l),
            None => self.create_compute_pipeline(dxil),
        }
        .map(Some)
    }
    /// Names a pipeline for diagnostics (`BAREMETAL_TRACE_GPU_FAILS`); the default does nothing.
    fn name_pipeline(&self, _p: &Self::Pipeline, _name: &str) {}
    /// Queue the work and return; never waits for the GPU.
    fn submit(&self, queue: &Self::Queue, work: &Submission<'_, Self>) -> Result<(), String>;
    /// `ID3D12Fence::Signal` from the CPU: queues waiting for `value` go on.
    fn signal(&self, fence: &Self::Fence, value: u64);
    /// `GetCompletedValue`.
    fn completed(&self, fence: &Self::Fence) -> u64;
    /// Block until the fence reaches `value`; false on timeout.
    fn wait(&self, fence: &Self::Fence, value: u64, timeout_ms: u64) -> bool;
    /// A closure that blocks the calling thread for up to `timeout_ms` until the fence reaches
    /// `value` (true when it did), usable after the caller let go of the backend and its lock;
    /// `None` when the backend can only be polled (the default).
    fn blocker(&self, _fence: &Self::Fence, _value: u64) -> Option<Box<dyn FnOnce(u64) -> bool>> {
        None
    }
    /// Number of command buffers currently committed and not yet completed on `queue`.
    /// Backends that do not track per-queue backlog return `u64::MAX`, keeping bounded GPU event
    /// wait lowering disabled.
    fn queue_in_flight(&self, _queue: &Self::Queue) -> u64 {
        u64::MAX
    }
    /// Exact `(committed_cbs, completed_cbs)` monotonic sequence pair for `queue`, when tracked.
    /// Allows wait lowering to measure the exact number of uncompleted producer CBs ahead of a
    /// specific signal (`sig_cseq.saturating_sub(completed)`) rather than total queue depth.
    fn queue_commit_progress(&self, _queue: &Self::Queue) -> Option<(u64, u64)> {
        None
    }
    /// Total command buffers currently committed and not yet completed across all queues, when
    /// tracked (`0` when untracked).
    fn global_in_flight(&self) -> u64 {
        0
    }
    /// Whether command buffers carrying `signals` attach a completion error handler that
    /// unconditionally signals those events on CB error/abort, making bounded intra-frame GPU
    /// `encodeWaitForEvent` safe against Metal's 5-second `kIOGPUCommandBufferCallbackErrorTimeout`.
    fn supports_error_safe_event_wait(&self) -> bool {
        false
    }
}
