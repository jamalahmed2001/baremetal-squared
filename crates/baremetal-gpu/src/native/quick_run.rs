//! Ordered table mirrors with heap state borrowed across consecutive quick entries.
use super::mirror_cache::PrepMode;
use super::*;

type Classified = (usize, [u8; 12], Quick);
pub(super) type Views = Vec<(usize, crate::descriptor::View)>;
type TableWords = ([u32; 8], u32);

/// Minimum table-write batch size before waking `textures::helpers::run` for parallel disjoint
/// `addresses` + `strides` side-table writes.
const PARALLEL_QUICK_TABLE_MIN: usize = 256;

#[derive(Clone, Copy)]
struct TableWrite {
    index: usize,
    address: [u32; 8],
    stride: u32,
    image: u32,
    /// Skip read-before-write compare on newly mirrored `Quick::Cached` slots (record changed, so
    /// a blind volatile store avoids 3 dependent shared-memory reads per slot).
    blind: bool,
}

#[derive(Clone, Copy)]
struct RawTable {
    base: *mut u32,
    dwords: usize,
}
// SAFETY: `RawTable` borrows a `Pages<B>` buffer solely for the duration of `flush_table_writes`
// while the caller holds the `Ref<Option<Rc<Pages<B>>>>` guard; callers guarantee unique indices
// (`is_strictly_increasing`), so worker threads write disjoint slots.
unsafe impl Send for RawTable {}
unsafe impl Sync for RawTable {}

impl RawTable {
    #[inline]
    fn from_pages<B: DescriptorBackend>(pages: &Pages<B>) -> Self {
        Self {
            base: pages.ptr().cast::<u32>(),
            dwords: pages.byte_len() / 4,
        }
    }
}

thread_local! {
    static QUICK_TABLE_WRITES: Cell<Vec<TableWrite>> = const { Cell::new(Vec::new()) };
}

#[inline]
fn is_strictly_increasing(entries: &[Classified]) -> bool {
    entries.windows(2).all(|w| w[0].0 < w[1].0)
}

/// Coalesced volatile 32-byte address-table store matching `addr::Pages::write_at`.
///
/// # Safety
/// `dst..dst.add(8)` must be live, writable, and 4-byte aligned.
#[inline]
unsafe fn write_address_volatile(dst: *mut u32, words: &[u32; 8]) {
    #[cfg(target_endian = "little")]
    {
        let align = dst as usize;
        if align & 15 == 0 {
            let lo = u128::from(words[0])
                | (u128::from(words[1]) << 32)
                | (u128::from(words[2]) << 64)
                | (u128::from(words[3]) << 96);
            let hi = u128::from(words[4])
                | (u128::from(words[5]) << 32)
                | (u128::from(words[6]) << 64)
                | (u128::from(words[7]) << 96);
            let p = dst.cast::<u128>();
            // SAFETY: `dst` is 16-byte aligned and covers 32 bytes (`8 * 4`).
            unsafe {
                p.write_volatile(lo);
                p.add(1).write_volatile(hi);
            }
            return;
        }
        if align & 7 == 0 {
            let p = dst.cast::<u64>();
            for k in 0..4 {
                let q = u64::from(words[k * 2]) | (u64::from(words[k * 2 + 1]) << 32);
                // SAFETY: `dst` is 8-byte aligned and covers 32 bytes.
                unsafe { p.add(k).write_volatile(q) };
            }
            return;
        }
    }
    for (i, &w) in words.iter().enumerate() {
        // SAFETY: caller guarantees `dst..dst.add(8)` is live and 4-byte aligned.
        unsafe { dst.add(i).write_volatile(w) };
    }
}

#[inline]
fn apply_table_writes(writes: &[TableWrite], addr: Option<RawTable>, stride: Option<RawTable>) {
    let nviews = baremetal_shader::emit::HEAP_VIEWS as usize;
    for w in writes {
        if let Some(table) = addr {
            let at = 8 * w.index;
            // SAFETY: caller verified `writes` is strictly increasing and `8 * last.index + 8 <= table.dwords`;
            // every `w.index` in `writes` is unique so concurrent workers touch disjoint ranges.
            let dst = unsafe { table.base.add(at) };
            let same = !w.blind
                && unsafe {
                    let cur = dst.cast::<[u64; 4]>().read_unaligned();
                    let want: [u64; 4] = std::mem::transmute(w.address);
                    ((cur[0] ^ want[0])
                        | (cur[1] ^ want[1])
                        | (cur[2] ^ want[2])
                        | (cur[3] ^ want[3]))
                        == 0
                };
            if !same {
                // SAFETY: `dst..dst.add(8)` is live, writable, and 4-byte aligned.
                unsafe { write_address_volatile(dst, &w.address) };
            }
        }
        if let Some(table) = stride
            && w.index < nviews
        {
            // SAFETY: caller verified `nviews + max_stride_index < table.dwords` and unique indices.
            unsafe {
                let p0 = table.base.add(w.index);
                let p1 = table.base.add(nviews + w.index);
                if w.blind || p0.read() != w.stride || p1.read() != w.image {
                    p0.write_volatile(w.stride);
                    p1.write_volatile(w.image);
                }
            }
        }
    }
}

fn flush_table_writes(writes: &[TableWrite], addr: Option<RawTable>, stride: Option<RawTable>) {
    if writes.is_empty() {
        return;
    }
    let nviews = baremetal_shader::emit::HEAP_VIEWS as usize;
    let mut max_idx = 0usize;
    let mut max_in_range: Option<usize> = None;
    for w in writes {
        if w.index > max_idx {
            max_idx = w.index;
        }
        if w.index < nviews {
            max_in_range = Some(max_in_range.map_or(w.index, |m| m.max(w.index)));
        }
    }
    if let Some(table) = addr {
        assert!(
            8 * max_idx + 8 <= table.dwords,
            "address table index {} out of bounds",
            max_idx
        );
    }
    if let Some(table) = stride
        && let Some(max_v) = max_in_range
    {
        assert!(
            nviews + max_v < table.dwords,
            "stride table index {} out of bounds",
            max_v
        );
    }
    if writes.len() >= PARALLEL_QUICK_TABLE_MIN {
        let threads = crate::native::textures::helpers::HELPERS + 1;
        let chunk = writes.len().div_ceil(threads).max(16);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || loop {
            let start = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
            if start >= writes.len() {
                break;
            }
            let end = (start + chunk).min(writes.len());
            apply_table_writes(&writes[start..end], addr, stride);
        };
        if crate::native::textures::helpers::run(&work) {
            return;
        }
    }
    apply_table_writes(writes, addr, stride);
}

#[inline(always)]
#[allow(dead_code)] // remirror-fast foreign helper; call sites inline today
pub(super) fn reusable_foreign<B: GraphicsBackend>(
    heap: &NativeHeap<B>,
    index: usize,
    previous: &[u8; 12],
) -> bool {
    // A pending non-view records a prior clear. With no stamp or auxiliary views, only
    // the pending bytes would change, and those bytes cannot match a future view record.
    super::record_tag(previous) != baremetal_backend::guest_descriptor::VIEW_TAG
        && heap.slot_has_views.borrow().get(index >> 6)
            .is_none_or(|word| word & (1u64 << (index & 63)) == 0)
}

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new(mode: PrepMode) -> Self {
        Self {
            mode,
            differences: Cell::new(0),
        }
    }

    #[inline(always)]
    pub(super) fn is_off(&self) -> bool {
        self.mode == PrepMode::Off
    }

    pub(super) fn mode(&self, descriptor_trace: bool) -> PrepMode {
        // These traces inspect the old slot through the ordered mirror callback.
        if self.mode != PrepMode::Off && (descriptor_trace || super::super::silent::on()) {
            PrepMode::Off
        } else {
            self.mode
        }
    }

    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

struct Buffer<Buf> {
    buf: Rc<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    words: Option<[u64; 3]>,
    pool_way: Option<usize>,
    from_search: bool,
}

/// Per-table filter telling `run_quick` which heap indices may promote cached `TypedBuffer` views.
#[derive(Clone, Copy)]
pub(super) enum TypedPromote<'a> {
    None,
    All,
    Mask(usize, u64),
    /// Sorted unique heap indices (from `HeapBatch::promote_slots`).
    Slots(&'a [usize]),
}

impl TypedPromote<'_> {
    #[inline]
    pub(super) fn wants(self, index: usize) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Mask(base, bits) => index.checked_sub(base).is_some_and(|o| o < 64 && (bits >> o) & 1 != 0),
            Self::Slots(slots) => slots.binary_search(&index).is_ok(),
        }
    }
}

struct LazyWriter<'a, B: DescriptorBackend> {
    backend: &'a B,
    heap: &'a B::Heap,
    writer: Option<B::HeapWriter<'a>>,
}

impl<'a, B: DescriptorBackend> LazyWriter<'a, B> {
    #[inline]
    fn get(&mut self) -> &mut B::HeapWriter<'a> {
        self.writer
            .get_or_insert_with(|| self.backend.begin_heap_writes(self.heap))
    }
}

impl<B: DescriptorBackend> mirror_cache::HeapWriteSink<B> for LazyWriter<'_, B> {
    #[inline]
    fn write_descriptor(&mut self, index: usize, entry: &B::Descriptor) {
        self.get().write_descriptor(index, entry);
    }

    #[inline]
    fn write_buffer_words(&mut self, index: usize, buffer: &B::Buffer, words: [u64; 3], size: u32) {
        self.get().write_buffer_words(index, buffer, words, size);
    }

    #[inline]
    fn write_buffer(&mut self, index: usize, buffer: &B::Buffer, ptr: *const u8, size: u32) {
        self.get().write_buffer(index, buffer, ptr, size);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn run_quick(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        deps: (u64, u64),
        (mode, fast): (PrepMode, PrepMode),
        promote_typed: TypedPromote<'_>,
        mut ordered: impl FnMut(Classified),
    ) -> Option<usize> {
        while let Some(&(_, _, kind)) = entries.first() {
            if mode == PrepMode::On && !matches!(kind, Quick::General) {
                let n = match fast {
                    PrepMode::Off => self.quick_run_prefix::<0, _>(
                        heap,
                        entries,
                        cached_hits,
                        views,
                        deps,
                        promote_typed,
                        self.backend.begin_heap_writes(&heap.heap),
                    ),
                    PrepMode::On => self.quick_run_prefix::<1, _>(
                        heap,
                        entries,
                        cached_hits,
                        views,
                        deps,
                        promote_typed,
                        LazyWriter {
                            backend: &self.backend,
                            heap: &heap.heap,
                            writer: None,
                        },
                    ),
                    PrepMode::Verify => self.quick_run_prefix::<2, _>(
                        heap,
                        entries,
                        cached_hits,
                        views,
                        deps,
                        promote_typed,
                        self.backend.begin_heap_writes(&heap.heap),
                    ),
                };
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
            }
            let Some(&entry) = entries.first() else { break };
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, views, deps))
                .flatten();
            ordered(entry);
            if let Some((generation, expected)) = expected
                && generation == self.memory.generation()
            {
                self.compare_quick(heap, entry.0, expected);
            }
            if self.resources_epoch.get() != deps.1 {
                return Some(entry.0 + 1);
            }
            entries = &entries[1..];
        }
        None
    }

    /// Processes as many leading `entries` as can complete without ordered fallback, returning the
    /// number of entries mirrored (used by `descriptor_batch::batch_tables` under `GUEST_DESCRIPTORS=1`).
    pub(super) fn run_quick_batch(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        deps: (u64, u64),
        fast: PrepMode,
    ) -> usize {
        self.run_quick_batch_promoted(heap, entries, cached_hits, views, deps, fast, TypedPromote::None)
    }

    /// Like `run_quick_batch`, but may promote cached typed-buffer descriptors for selected slots.
    pub(super) fn run_quick_batch_promoted(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        deps: (u64, u64),
        fast: PrepMode,
        promote_typed: TypedPromote<'_>,
    ) -> usize {
        if entries.is_empty() {
            return 0;
        }
        match fast {
            PrepMode::Off => self.quick_run_prefix::<0, _>(
                heap,
                entries,
                cached_hits,
                views,
                deps,
                promote_typed,
                self.backend.begin_heap_writes(&heap.heap),
            ),
            PrepMode::On => self.quick_run_prefix::<1, _>(
                heap,
                entries,
                cached_hits,
                views,
                deps,
                promote_typed,
                LazyWriter {
                    backend: &self.backend,
                    heap: &heap.heap,
                    writer: None,
                },
            ),
            PrepMode::Verify => self.quick_run_prefix::<2, _>(
                heap,
                entries,
                cached_hits,
                views,
                deps,
                promote_typed,
                self.backend.begin_heap_writes(&heap.heap),
            ),
        }
    }

    fn quick_run_prefix<const FAST: u8, W: mirror_cache::HeapWriteSink<B>>(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        (memory, epoch): (u64, u64),
        promote_typed: TypedPromote<'_>,
        mut writer: W,
    ) -> usize {
        struct AuxViews<'a> {
            spanned: std::cell::RefMut<'a, super::super::list::SpannedEntries>,
            unmapped: std::cell::RefMut<'a, std::collections::BTreeMap<usize, (u64, u64)>>,
            own: std::cell::RefMut<'a, super::super::list::OwnShown>,
            uavs: std::cell::RefMut<'a, super::super::entries::Entries<usize>>,
            srvs: std::cell::RefMut<'a, super::super::entries::Entries<usize>>,
            depth: std::cell::RefMut<'a, super::super::entries::Entries<usize>>,
            live: u8,
        }
        const LIVE_SPANNED: u8 = 1 << 0;
        const LIVE_UNMAPPED: u8 = 1 << 1;
        const LIVE_OWN: u8 = 1 << 2;
        const LIVE_UAVS: u8 = 1 << 3;
        const LIVE_SRVS: u8 = 1 << 4;
        const LIVE_DEPTH: u8 = 1 << 5;
        impl<'a> AuxViews<'a> {
            #[cold]
            #[inline(never)]
            fn borrow<B: GraphicsBackend>(heap: &'a NativeHeap<B>) -> Self {
                let spanned = heap.spanned.borrow_mut();
                let unmapped = heap.unmapped.borrow_mut();
                let own = heap.own_buffers.borrow_mut();
                let uavs = heap.twin_uavs.borrow_mut();
                let srvs = heap.twin_srvs.borrow_mut();
                let depth = heap.depth_srvs.borrow_mut();
                let live = (u8::from(!spanned.is_empty()) * LIVE_SPANNED)
                    | (u8::from(!unmapped.is_empty()) * LIVE_UNMAPPED)
                    | (u8::from(!own.of.is_empty()) * LIVE_OWN)
                    | (u8::from(!uavs.is_empty()) * LIVE_UAVS)
                    | (u8::from(!srvs.is_empty()) * LIVE_SRVS)
                    | (u8::from(!depth.is_empty()) * LIVE_DEPTH);
                Self { spanned, unmapped, own, uavs, srvs, depth, live }
            }

            #[inline]
            fn remove(&mut self, index: usize) {
                if self.live == 0 {
                    return;
                }
                if self.live & LIVE_SPANNED != 0 {
                    self.spanned.remove(&index);
                    if self.spanned.is_empty() { self.live &= !LIVE_SPANNED; }
                }
                if self.live & LIVE_UNMAPPED != 0 {
                    self.unmapped.remove(&index);
                    if self.unmapped.is_empty() { self.live &= !LIVE_UNMAPPED; }
                }
                if self.live & LIVE_OWN != 0 {
                    self.own.of.remove(&index);
                    if self.own.of.is_empty() { self.live &= !LIVE_OWN; }
                }
                if self.live & LIVE_UAVS != 0 {
                    self.uavs.remove(&index);
                    if self.uavs.is_empty() { self.live &= !LIVE_UAVS; }
                }
                if self.live & LIVE_SRVS != 0 {
                    self.srvs.remove(&index);
                    if self.srvs.is_empty() { self.live &= !LIVE_SRVS; }
                }
                if self.live & LIVE_DEPTH != 0 {
                    self.depth.remove(&index);
                    if self.depth.is_empty() { self.live &= !LIVE_DEPTH; }
                }
            }
        }
        // Batch-scoped heap borrows (writer/helpers never re-borrow these).
        let (mut mirrored, mut pending) =
            (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
        let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
        let mut title = heap.title_views.borrow_mut();
        let mut title_nonempty = !title.is_empty();
        let mut typed = heap.typed_pending.borrow_mut();
        let mut typed_nonempty = typed.has_any_metadata();
        let mut images = heap.images.borrow_mut();
        let mut images_nonempty = !images.of.is_empty();
        let mut slot_views = heap.slot_has_views.borrow_mut();
        let mut cleared_zero = heap.cleared_zero.borrow_mut();
        let mut aux: Option<AuxViews<'_>> = None;
        let mut has_pending = !pending.is_empty();
        let mirror_cache = self.cache_mirrors.then(|| self.mirror_cache.borrow());
        #[inline(always)]
        fn clear_bit(bits: &mut [u64], index: usize) {
            if let Some(word) = bits.get_mut(index >> 6) {
                let mask = 1u64 << (index & 63);
                if (*word & mask) != 0 {
                    *word &= !mask;
                }
            }
        }
        #[inline(always)]
        fn take_slot_view_bit(bits: &mut [u64], index: usize) -> bool {
            let word_idx = index >> 6;
            if let Some(word) = bits.get_mut(word_idx) {
                let mask = 1u64 << (index & 63);
                if (*word & mask) != 0 {
                    *word &= !mask;
                    return true;
                }
            }
            false
        }
        #[inline(always)]
        fn set_slot_view_bit(bits: &mut Vec<u64>, index: usize) {
            let word_idx = index >> 6;
            if word_idx >= bits.len() {
                bits.resize(word_idx + 1, 0);
            }
            let mask = 1u64 << (index & 63);
            if (bits[word_idx] & mask) == 0 {
                bits[word_idx] |= mask;
            }
        }
        let has_tables = addresses.is_some() || strides.is_some();
        let addr_ptr: Option<*mut u32> = addresses.as_deref().map(|p| p.ptr().cast::<u32>());
        let stride_ptr: Option<*mut u32> = strides.as_deref().map(|p| p.ptr().cast::<u32>());
        // Defer side-table writes (`addresses` + `strides`) for parallel 6-thread flush when the
        // batch is large enough and indices are strictly increasing (fail-closed to serial on any
        // duplicate/unsorted index or in `FAST == 2` verify mode).
        let defer_tables = has_tables
            && FAST != 2
            && entries.len() >= PARALLEL_QUICK_TABLE_MIN
            && is_strictly_increasing(entries);
        let mut deferred_tables = if defer_tables {
            let mut v = QUICK_TABLE_WRITES.with(Cell::take);
            v.clear();
            v
        } else {
            Vec::new()
        };
        // Skip volatile table stores when the destination dwords already match (common on
        // unflagged already-zeroed Nothing/Buffer slots).
        let write_addresses = |pages: &Pages<B>, base: *mut u32, index: usize, address: &[u32; 8]| {
            let at = 8 * index;
            // SAFETY: address tables allocate 8 dwords per heap slot; `base` is that table.
            // Branchless 4×u64 XOR-OR compare (4 registers) instead of slice/`memcmp`.
            let same = unsafe {
                let p = base.add(at).cast::<[u64; 4]>();
                let cur = p.read_unaligned();
                let want: [u64; 4] = std::mem::transmute(*address);
                ((cur[0] ^ want[0]) | (cur[1] ^ want[1]) | (cur[2] ^ want[2]) | (cur[3] ^ want[3]))
                    == 0
            };
            if !same {
                pages.write_at(at, address);
            }
        };
        let write_strides = |pages: &Pages<B>, base: *mut u32, index: usize, stride: u32, image: u32| {
            let nviews = baremetal_shader::emit::HEAP_VIEWS as usize;
            if index >= nviews {
                return;
            }
            // SAFETY: stride table is `HEAP_VIEWS` stride dwords then `HEAP_VIEWS` image dwords.
            let same = unsafe {
                base.add(index).read() == stride && base.add(nviews + index).read() == image
            };
            if !same {
                Self::write_stride_words(pages, index, stride, image);
            }
        };
        let tables = |index, kind| {
            let (address, stride) = self.quick_table_words(index, kind, views);
            if let (Some(pages), Some(base)) = (addresses.as_deref(), addr_ptr) {
                write_addresses(pages, base, index, &address);
            }
            if let (Some(pages), Some(base)) = (strides.as_deref(), stride_ptr) {
                write_strides(pages, base, index, stride, 0);
            }
        };
        let mut pool = None;
        let mut cache = None;
        let mut pool_chunks = None;
        let mut foreign_miss = None;
        #[cfg(target_os = "macos")]
        let mut cache_working = None;
        let entry_on = self.entry_mode.get() == EntryMode::On;
        let freed_views = crate::descriptor::freed_views();
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        let cz_skip = super::cleared_zero_skip_enabled();
        let trace_mirrors = self.trace_mirrors;
        #[cfg(target_os = "macos")]
        let trace_frame = trace_mirrors.then(crate::frame::current);
        let mut processed = 0;
        let mut local_entry_hits = 0u64;
        let mut image_mirrored_changed = false;
        let mut local_miss_foreign = 0u64;
        let mut local_miss_empty = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_pool_last = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_pool_search = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_mirror_cached = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_cache_working = 0u64;
        for &(index, record, kind) in entries {
            let verify_foreign = FAST == 2 && matches!(kind, Quick::VerifyForeign);
            let kind = if verify_foreign {
                Quick::Nothing { kind: Nothing::Foreign, words: Some(([0; 8], 0)) }
            } else {
                kind
            };
            match kind {
                Quick::Cached(hit_idx) => {
                    // Already validated and captured in `classify_changes` under the exact same
                    // `(memory, epoch)` and `spans` versions — zero second hash lookup!
                    let c = &cached_hits[hit_idx as usize];
                    // `classify_changes` / `parallel_hits` already touched `observed_frame`; only
                    // touch here if untouched (avoids duplicate `try_borrow()` + `touch()` churn).
                    if c.observed_frame.get() == 0
                        && let Some(mc) = mirror_cache.as_deref()
                    {
                        c.observed_frame.set(mc.touch());
                    }
                    #[cfg(target_os = "macos")]
                    if let Some(frame) = trace_frame {
                        let working = cache_working.get_or_insert_with(|| {
                            let mut w = self.cache_working.borrow_mut();
                            if w.0 != frame {
                                w.0 = frame;
                                w.1.clear();
                            }
                            w
                        });
                        if working.1.insert(record) {
                            local_cache_working += 1;
                        }
                    }
                    // Field-wise copy with the current memory generation (avoids clone-then-mutate).
                    let extra = if c.title.is_none() { STAMP_NO_TITLE } else { 0 }
                        | if c.image.is_none() { STAMP_NO_IMAGE } else { 0 };
                    let st = MirrorStamp {
                        memory,
                        epoch: StampEpoch::new(c.stamp.epoch.get()),
                        payload: c.stamp.payload,
                        record: c.stamp.record,
                        flags: c.stamp.flags,
                    }
                    .with_extra_flags(extra);
                    let new_res = st.resources().is_some();
                    // When `old` is `None`, do not assume `STAMP_NO_IMAGE`: an earlier
                    // `remirror_shown` / `mirror_index` may have dropped the stamp while
                    // `images.of` still held a slot entry. Keep `STAMP_NO_TITLE` to match
                    // ordered `forget_entry` (which preserves unmapped `title_views`).
                    let (prev_flags, prev_res) = mirrored.replace_with_prev_map(index, st, |old| {
                        old.map_or((STAMP_NO_TITLE, false), |o| {
                            (o.flags_u8(), o.resources().is_some())
                        })
                    });
                    image_mirrored_changed |= prev_res || new_res || c.image.is_some();
                    let clean = prev_flags & STAMP_QUICK_BUFFER == 0;
                    if clean && take_slot_view_bit(&mut slot_views, index) {
                        aux.get_or_insert_with(|| AuxViews::borrow(heap)).remove(index);
                    }
                    let direct_typed = if let Some((entry, is_typed)) = c.typed.get()
                        && (promote_typed.wants(index) || c.typed_raw_compat.get())
                    {
                        writer.write_descriptor(index, entry);
                        self.typed_views
                            .set(self.typed_views.get() + u64::from(*is_typed));
                        true
                    } else {
                        writer.write_descriptor(index, &c.entry);
                        false
                    };
                    clear_bit(&mut cleared_zero, index);
                    if has_tables {
                        if defer_tables {
                            deferred_tables.push(TableWrite {
                                index,
                                address: c.address,
                                stride: c.stride,
                                image: c.image_word,
                                blind: true,
                            });
                        } else {
                            // Cached slots already passed classify's change check; blind volatile
                            // stores skip 3 dependent GPU-shared reads per slot on serial too.
                            if let Some(pages) = addresses.as_deref() {
                                pages.write_at(8 * index, &c.address);
                            }
                            if let Some(pages) = strides.as_deref() {
                                Self::write_stride_words(pages, index, c.stride, c.image_word);
                            }
                        }
                    }
                    if c.has_aux {
                        let a = aux.get_or_insert_with(|| AuxViews::borrow(heap));
                        if let Some(span) = c.span {
                            a.spanned.insert(index, span);
                            a.live |= LIVE_SPANNED;
                        }
                        if let Some(key) = c.twin_uav {
                            a.uavs.insert(index, key);
                            a.live |= LIVE_UAVS;
                        }
                        if let Some(key) = c.twin_srv {
                            a.srvs.insert(index, key);
                            a.live |= LIVE_SRVS;
                        }
                        if let Some(key) = c.depth_srv {
                            a.depth.insert(index, key);
                            a.live |= LIVE_DEPTH;
                        }
                        set_slot_view_bit(&mut slot_views, index);
                    }
                    if let Some(tv) = c.title {
                        title.insert(index, tv);
                        title_nonempty = true;
                    } else if title_nonempty && !MirrorStamp::no_title(prev_flags) {
                        title.remove(&index);
                        title_nonempty = !title.is_empty();
                    }
                    match c.image {
                        Some(key) => {
                            if images.of.insert(index, key) != Some(key) {
                                let list = images.entries.entry(key).or_default();
                                if list.last() != Some(&index) {
                                    list.push(index);
                                }
                            }
                            images_nonempty = true;
                        }
                        None if clean && images_nonempty && !MirrorStamp::no_image(prev_flags) => {
                            if images.of.remove(&index).is_some() {
                                image_mirrored_changed = true;
                            }
                            images_nonempty = !images.of.is_empty();
                        }
                        None => {}
                    }
                    if !direct_typed && (c.pending.0 || c.pending.1) {
                        typed.set(index, c.pending.0, c.pending.1);
                        typed_nonempty = true;
                    } else if typed_nonempty && typed.has_slot_metadata(index) {
                        typed.set(index, false, false);
                        typed_nonempty = typed.has_any_metadata();
                    }
                    if has_pending {
                        pending.remove(&index);
                        has_pending = !pending.is_empty();
                    }
                    #[cfg(target_os = "macos")]
                    {
                        local_mirror_cached += 1;
                    }
                }
                Quick::Buffer {
                    addr,
                    size,
                    key,
                    constant,
                    words: table_words,
                } => {
                    let pool = pool.get_or_insert_with(|| self.last_pool.borrow_mut());
                    let quick_hit = {
                        let cache_ref = if entry_on {
                            Some(&**cache.get_or_insert_with(|| self.entry_cache.borrow()))
                        } else {
                            None
                        };
                        let pc = pool_chunks.get_or_insert_with(|| self.pool_chunks.borrow_buffers());
                        self.quick_buffer(record, addr, size, pool, pc.as_deref(), cache_ref, freed_views)
                    };
                    let Some(buffer) = quick_hit.or_else(|| {
                        // Drop read-only borrows before resolving a missed single-mapping pool inline
                        // so >4 pools in one submission never break `quick_run_prefix` or `HeapWriteBatch`.
                        pool_chunks = None;
                        cache = None;
                        self.resolve_quick_buffer_inline(
                            record,
                            addr,
                            size,
                            key,
                            constant,
                            table_words,
                            pool,
                            entry_on,
                            memory,
                            epoch,
                            freed_views,
                        )
                    }) else {
                        // Let the ordered path drain releases or resolve a multi-mapping span /
                        // own buffer / unmapped view once these borrows have been dropped.
                        break;
                    };
                    if let Some(way) = buffer.pool_way
                        && way != 0
                    {
                        pool.hits.swap(0, way);
                    }
                    if buffer.pool_way.is_none() {
                        local_entry_hits += 1;
                    } else if buffer.from_search {
                        #[cfg(target_os = "macos")]
                        {
                            local_pool_search += 1;
                        }
                    } else {
                        #[cfg(target_os = "macos")]
                        {
                            local_pool_last += 1;
                        }
                    }
                    let extra = if buffer.sig.is_none() { STAMP_NO_TITLE } else { 0 } | STAMP_NO_IMAGE;
                    let (prev_flags, prev_res) = mirrored.replace_with_prev_map(
                        index,
                        self.quick_stamp(record, memory, epoch, key)
                            .with_extra_flags(extra),
                        |old| {
                            old.map_or((STAMP_NO_TITLE, false), |o| {
                                (o.flags_u8(), o.resources().is_some())
                            })
                        },
                    );
                    image_mirrored_changed |= prev_res;
                    let clean = prev_flags & STAMP_QUICK_BUFFER == 0;
                    if clean && take_slot_view_bit(&mut slot_views, index) {
                        aux.get_or_insert_with(|| AuxViews::borrow(heap)).remove(index);
                    }
                    if has_tables {
                        let (address, stride) = self.quick_table_words(index, kind, views);
                        if defer_tables {
                            deferred_tables.push(TableWrite {
                                index,
                                address,
                                stride,
                                image: 0,
                                blind: true,
                            });
                        } else {
                            // Buffer slots already passed classify's change check; blind volatile
                            // stores skip 3 dependent GPU-shared reads per slot (matching Cached).
                            if let Some(pages) = addresses.as_deref() {
                                pages.write_at(8 * index, &address);
                            }
                            if let Some(pages) = strides.as_deref() {
                                Self::write_stride_words(pages, index, stride, 0);
                            }
                        }
                    }
                    if let Some(sig) = buffer.sig {
                        title.insert(index, (addr, u64::from(size), Some(sig)));
                        title_nonempty = true;
                    } else if title_nonempty && !MirrorStamp::no_title(prev_flags) {
                        title.remove(&index);
                        title_nonempty = !title.is_empty();
                    }
                    // Raw backend writes only touch the backend heap.
                    if let Some(words) = buffer.words {
                        writer.write_buffer_words(index, &buffer.buf, words, size);
                    } else {
                        writer.write_buffer(index, &buffer.buf, buffer.ptr, size);
                    }
                    clear_bit(&mut cleared_zero, index);
                    if clean {
                        if typed_nonempty && typed.has_slot_metadata(index) {
                            typed.set(index, false, false);
                            typed_nonempty = typed.has_any_metadata();
                        }
                        if images_nonempty && !MirrorStamp::no_image(prev_flags) {
                            if images.of.remove(&index).is_some() {
                                image_mirrored_changed = true;
                            }
                            images_nonempty = !images.of.is_empty();
                        }
                    }
                    if has_pending {
                        pending.remove(&index);
                        has_pending = !pending.is_empty();
                    }
                    self.count_quick(record, None, constant);
                    // Cached/Nothing never bump resources_epoch — check only after Buffer.
                    processed += 1;
                    if self.resources_epoch.get() != epoch {
                        break;
                    }
                    continue;
                }
                Quick::Nothing { kind: reason, .. }
                    if super::record_tag(&record) != view_tag
                        || mirror_cache.as_ref().is_none_or(|c| !c.contains_key(&record)) =>
                {
                    // No Metal clear_entry here (matches mirror_quick_with); skip table stores when already_zeroed.
                    let before = if FAST == 2 && verify_foreign {
                        Some(Self::quick_slot_words(
                            index,
                            self.backend.argument_words(&heap.heap, index),
                            addresses.as_deref(),
                            strides.as_deref(),
                        ))
                    } else {
                        None
                    };
                    let previous = if !mirrored.is_empty() {
                        mirrored.remove(&index)
                    } else {
                        None
                    };
                    let prev_flags = previous
                        .as_ref()
                        .map_or(STAMP_NO_TITLE, MirrorStamp::flags_u8);
                    if previous.as_ref().is_some_and(|s| s.resources().is_some()) {
                        image_mirrored_changed = true;
                    }
                    if title_nonempty && !MirrorStamp::no_title(prev_flags) {
                        title.remove(&index);
                        title_nonempty = !title.is_empty();
                    }
                    if images_nonempty && !MirrorStamp::no_image(prev_flags) {
                        if images.of.remove(&index).is_some() {
                            image_mirrored_changed = true;
                        }
                        images_nonempty = !images.of.is_empty();
                    }
                    let removed_views = !previous.as_ref().is_some_and(|s| s.quick_buffer())
                        && take_slot_view_bit(&mut slot_views, index);
                    if removed_views {
                        aux.get_or_insert_with(|| AuxViews::borrow(heap)).remove(index);
                    }
                    if typed_nonempty && typed.has_slot_metadata(index) {
                        typed.set(index, false, false);
                        typed_nonempty = typed.has_any_metadata();
                    }
                    let zero_nothing = matches!(reason, Nothing::Empty | Nothing::Foreign);
                    let no_aux = slot_views
                        .get(index >> 6)
                        .is_none_or(|word| word & (1u64 << (index & 63)) == 0);
                    let will_set_cz = zero_nothing && no_aux;
                    let verify_foreign_active = FAST == 2 && verify_foreign;
                    let skip_pending = !verify_foreign_active
                        && (super::record_is_zero(&record)
                            || super::is_freelist_slot(&record, heap.count)
                            || (cz_skip
                                && will_set_cz
                                && super::record_tag(&record) != view_tag
                                && !super::guest_descriptors::direct_record(&record)));
                    let mut inserted_pending = None;
                    let prev_pending = if skip_pending {
                        if has_pending {
                            let old = pending.remove(&index);
                            has_pending = !pending.is_empty();
                            old
                        } else {
                            None
                        }
                    } else {
                        let pending_val =
                            super::pending_state_for_nothing(record, reason, memory, epoch);
                        inserted_pending = Some(pending_val);
                        has_pending = true;
                        pending.insert(index, pending_val)
                    };
                    // Prior non-view pending, or the cleared_zero bit (on an unstamped or
                    // fixed-null slot such as NULL_VSHARP), proves address/stride tables are
                    // already zero — skip redundant GPU-shared reads and stores.
                    let cz_already_set = cleared_zero
                        .get(index >> 6)
                        .is_some_and(|word| word & (1u64 << (index & 63)) != 0);
                    let already_zeroed = zero_nothing
                        && !verify_foreign_active
                        && ((previous.is_none()
                            && (prev_pending.is_some_and(|(old_record, ..)| {
                                super::record_tag(&old_record) != view_tag
                            }) || cz_already_set))
                            || (cz_already_set
                                && previous.as_ref().is_some_and(MirrorStamp::fixed_null)));
                    if already_zeroed {
                        // Aux may have been dropped above; keep the cleared_zero bit set.
                        set_slot_view_bit(&mut cleared_zero, index);
                    } else {
                        if has_tables {
                            if defer_tables {
                                let (address, stride, blind) = if zero_nothing {
                                    ([0; 8], 0, previous.is_some())
                                } else {
                                    let (a, s) = self.quick_table_words(index, kind, views);
                                    (a, s, false)
                                };
                                deferred_tables.push(TableWrite {
                                    index,
                                    address,
                                    stride,
                                    image: 0,
                                    blind,
                                });
                            } else if zero_nothing && previous.is_some() {
                                // Overwriting a non-null mirrored stamp: blind volatile zero stores
                                // skip 3 dependent GPU-shared coherent reads per slot (matching Cached).
                                if let Some(pages) = addresses.as_deref() {
                                    pages.write_at(8 * index, &[0; 8]);
                                }
                                if let Some(pages) = strides.as_deref() {
                                    Self::write_stride_words(pages, index, 0, 0);
                                }
                            } else {
                                tables(index, kind);
                            }
                        }
                        if will_set_cz {
                            set_slot_view_bit(&mut cleared_zero, index);
                        } else {
                            clear_bit(&mut cleared_zero, index);
                        }
                    }
                    if FAST == 2
                        && let Some(before) = before
                        && (!already_zeroed
                            || removed_views
                            || before
                                != Self::quick_slot_words(
                                    index,
                                    self.backend.argument_words(&heap.heap, index),
                                    addresses.as_deref(),
                                    strides.as_deref(),
                                )
                            || mirrored.contains_key(&index)
                            || (!skip_pending && pending.get(&index) != inserted_pending.as_ref())
                            || (skip_pending && pending.contains_key(&index)))
                    {
                        self.remirror_foreign_difference(heap, index);
                    }
                    match reason {
                        Nothing::Foreign => {
                            if !(will_set_cz && cz_skip)
                                && super::ForeignMissCache::is_cacheable(&record)
                            {
                                foreign_miss
                                    .get_or_insert_with(|| self.foreign_miss.borrow_mut())
                                    .insert(&record);
                            }
                            local_miss_foreign += 1;
                        }
                        Nothing::Empty => {
                            local_miss_empty += 1;
                        }
                        _ => {
                            self.count_quick(record, Some(reason), false);
                        }
                    }
                }
                _ => break,
            }
            processed += 1;
        }
        drop(foreign_miss);
        #[cfg(target_os = "macos")]
        drop(cache_working);
        if !deferred_tables.is_empty() {
            flush_table_writes(
                &deferred_tables,
                addresses.as_deref().map(RawTable::from_pages),
                strides.as_deref().map(RawTable::from_pages),
            );
        }
        if defer_tables {
            deferred_tables.clear();
            QUICK_TABLE_WRITES.with(|cell| cell.set(deferred_tables));
        }
        drop(writer);
        if image_mirrored_changed {
            self.bump_image_mirrored_ver();
        }
        if local_entry_hits != 0 {
            self.entry_hits.set(self.entry_hits.get() + local_entry_hits);
        }
        let local_zero_nothing = local_miss_foreign + local_miss_empty;
        #[cfg(test)]
        if local_zero_nothing != 0 {
            self.quick_mirrored
                .set(self.quick_mirrored.get() + local_zero_nothing);
        }
        #[cfg(target_os = "macos")]
        if trace_mirrors {
            if processed != 0 {
                frame_time::count(Metric::Mirrors, processed as u64);
            }
            if local_mirror_cached != 0 {
                frame_time::count(Metric::MirrorCached, local_mirror_cached);
            }
            if local_cache_working != 0 {
                frame_time::count(Metric::CacheWorking, local_cache_working);
            }
            if local_entry_hits != 0 {
                frame_time::count(Metric::EntryCacheHits, local_entry_hits);
            }
            if local_pool_last != 0 {
                frame_time::count(Metric::PoolLast, local_pool_last);
            }
            if local_pool_search != 0 {
                frame_time::count(Metric::PoolSearch, local_pool_search);
            }
            if local_zero_nothing != 0 {
                let reason = if !self.cache_mirrors {
                    mirror_cache::Miss::Disabled
                } else {
                    mirror_cache::Miss::Uncacheable
                };
                frame_time::count(reason.metric(), local_zero_nothing);
                if local_miss_foreign != 0 {
                    frame_time::count(Metric::MissForeign, local_miss_foreign);
                }
                if local_miss_empty != 0 {
                    frame_time::count(Metric::MissEmpty, local_miss_empty);
                }
                frame_time::count(Metric::MirrorQuick, local_zero_nothing);
            }
        }
        processed
    }

    #[inline]
    fn quick_buffer(
        &self,
        record: [u8; 12],
        addr: u64,
        size: u32,
        pool: &PoolHits<B::Buffer>,
        pool_chunks: Option<&baremetal_core::fast_hash::HashMap<(usize, usize, usize), Rc<B::Buffer>>>,
        cache: Option<&EntryCache<B::Buffer>>,
        freed_views: u64,
    ) -> Option<Buffer<B::Buffer>> {
        if self.entry_mode.get() == EntryMode::Verify
            || self.quick_buffer_cleanup == PrepMode::Verify
        {
            return None;
        }
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        if cache.is_some_and(|c| {
            c.generation != generation
                || c.freed_views != freed_views
                || c.map.len() >= ENTRY_CACHE_LIMIT
        }) {
            return None;
        }

        // When counting cache hits and pool searches, keep their original lookup order.
        #[cfg(target_os = "macos")]
        let mapping_first = cache.is_none() || !self.trace_mirrors;
        #[cfg(not(target_os = "macos"))]
        let mapping_first = true;
        if mapping_first && pool.generation == generation {
            let end = addr.checked_add(u64::from(size.max(1)))?;
            for (way, hit) in pool.hits.iter().enumerate() {
                let Some((mapping, buf, buf_start, buf_end, sig)) = hit else {
                    continue;
                };
                if !(mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len)) {
                    continue;
                }
                let ptr_u = mapping.base + mapping.offset as usize + (addr - mapping.at) as usize;
                let need_end = ptr_u.saturating_add(size.max(1) as usize);
                let hit_buf = if ptr_u >= *buf_start && need_end <= *buf_end {
                    buf.clone()
                } else if let Some(chunks) = pool_chunks
                    && let Some(chunk_buf) = self.pool_chunks.lookup_cached(
                        chunks,
                        mapping.pool,
                        mapping.base,
                        mapping.pool_len as usize,
                        ptr_u,
                        size,
                    )
                {
                    chunk_buf
                } else {
                    continue;
                };
                // A buffer at an unaligned mapping edge can fit while its followed pages cross
                // the edge. Let the ordered resolver compute that signature.
                let sig = if !self.follow_pool_views || size == 0 {
                    None
                } else {
                    let (base, end) = Self::alias_range(addr, u64::from(size))?;
                    if base < mapping.at || end > mapping.at.saturating_add(mapping.len) {
                        return None;
                    }
                    *sig
                };
                let ptr = ptr_u as *const u8;
                let words = cache.and_then(|_| self.backend.buffer_words(&hit_buf, ptr, size));
                return Some(Buffer {
                    buf: hit_buf,
                    ptr,
                    sig,
                    words,
                    pool_way: Some(way),
                    from_search: false,
                });
            }
        }

        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let hit = cache?
            .map
            .get(&ticket)
            .filter(|h| h.addr == addr && h.size == size)?;
        Some(Buffer {
            buf: hit.buf.upgrade()?,
            ptr: hit.ptr,
            sig: hit.sig,
            words: Some(hit.words),
            pool_way: None,
            from_search: false,
        })
    }

    /// Resolves a single-mapping pool buffer inline after `quick_buffer` missed the 4-way
    /// `last_pool` (and `entry_cache`), updating `last_pool` and `entry_cache` so multi-pool
    /// submissions complete in one `quick_run_prefix` / `HeapWriteBatch` pass without stalling.
    #[allow(clippy::too_many_arguments)]
    #[cold]
    fn resolve_quick_buffer_inline(
        &self,
        record: [u8; 12],
        addr: u64,
        size: u32,
        key: Option<usize>,
        constant: bool,
        table_words: Option<([u32; 8], u32)>,
        pool: &mut PoolHits<B::Buffer>,
        entry_on: bool,
        memory: u64,
        epoch: u64,
        freed_views: u64,
    ) -> Option<Buffer<B::Buffer>> {
        if self.quick_run.mode(false) != PrepMode::On
            || self.entry_mode.get() == EntryMode::Verify
            || self.quick_buffer_cleanup == PrepMode::Verify
        {
            return None;
        }
        let generation = self.memory.generation();
        if generation != memory || generation != self.release_generation.get() {
            return None;
        }
        let end = addr.checked_add(u64::from(size.max(1)))?;
        let m = self.memory.mapping_at(addr)?;
        if !(m.at <= addr && end <= m.at.saturating_add(m.len)) {
            return None;
        }
        let of_mapping = self.pool_mapping_signature(&m, generation);
        let sig = if !self.follow_pool_views || size == 0 {
            None
        } else {
            let (base, a_end) = Self::alias_range(addr, u64::from(size))?;
            if base < m.at || a_end > m.at.saturating_add(m.len) {
                return None;
            }
            of_mapping
        };
        let off = (m.offset + (addr - m.at)) as usize;
        let (buf, buf_start, buf_end) = self
            .pool_buffer_span(m.pool, m.base, m.pool_len as usize, off, size as usize)
            .ok()?;
        if pool.generation != generation {
            *pool = PoolHits {
                generation,
                hits: Default::default(),
            };
        }
        let ways = if self.dense_entries { POOL_WAYS } else { 1 };
        crate::native::pool_chunks::PoolChunks::record_pool_hit(
            &mut pool.hits,
            ways,
            (m, buf.clone(), buf_start, buf_end, of_mapping),
        );
        let ptr = (m.base + off) as *const u8;
        let words = entry_on
            .then(|| self.backend.buffer_words(&buf, ptr, size))
            .flatten();
        if entry_on
            && let Some(w) = words
        {
            let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
            let mut ec = self.entry_cache.borrow_mut();
            if ec.generation != generation
                || ec.freed_views != freed_views
                || ec.map.len() >= ENTRY_CACHE_LIMIT
            {
                ec.map.clear();
                ec.generation = generation;
                ec.freed_views = freed_views;
            }
            ec.map.insert(
                ticket,
                EntryHit {
                    addr,
                    size,
                    key,
                    constant,
                    table_words,
                    resources_epoch: epoch,
                    buf: Rc::downgrade(&buf),
                    ptr,
                    sig,
                    words: w,
                },
            );
        }
        Some(Buffer {
            buf,
            ptr,
            sig,
            words,
            pool_way: Some(0),
            from_search: true,
        })
    }

    #[inline]
    fn quick_table_words(&self, index: usize, kind: Quick, views: &Views) -> TableWords {
        match kind {
            Quick::Buffer {
                words: Some(words), ..
            }
            | Quick::Nothing {
                words: Some(words), ..
            } => words,
            _ => {
                // Only undecoded views need the saved description. Read object metadata after
                // releasing the view-record lock, as in mirror_quick_with.
                let view = views
                    .binary_search_by_key(&index, |(i, _)| *i)
                    .ok()
                    .map(|i| &views[i].1);
                (self.address_words(view), self.stride_word(view))
            }
        }
    }

    pub(super) fn quick_stamp(
        &self,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        key: Option<usize>,
    ) -> MirrorStamp {
        MirrorStamp::new(
            record,
            memory,
            epoch,
            false,
            false,
            true,
            key.map(|key| (key, self.resource_version(key))),
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Slot {
    words: SlotWords,
    stamp: Option<MirrorStamp>,
}

#[derive(Debug, PartialEq, Eq)]
struct SlotWords {
    backend: Option<[u64; 3]>,
    address: Option<[u32; 8]>,
    stride: Option<[u32; 2]>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    #[cold]
    fn remirror_foreign_difference(&self, heap: &NativeHeap<B>, index: usize) {
        let differences = self.remirror_fast.differences.get() + 1;
        self.remirror_fast.differences.set(differences);
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::RemirrorFastMismatch, 1);
        if differences <= 64 {
            tracing::warn!(differences, heap = heap.start, index, "remirror foreign reuse differs from the legacy mirror");
        }
    }

    fn quick_slot_words(
        index: usize,
        backend: Option<[u64; 3]>,
        addresses: Option<&Pages<B>>,
        strides: Option<&Pages<B>>,
    ) -> SlotWords {
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        let read = |pages: &Pages<B>, at: usize| {
            // SAFETY: the tables allocate aligned dwords for these slots.
            unsafe { pages.ptr().cast::<u32>().add(at).read_volatile() }
        };
        SlotWords {
            backend,
            address: addresses.map(|p| std::array::from_fn(|i| read(p, 8 * index + i))),
            stride: strides.filter(|_| index < views).map(|p| [read(p, index), read(p, views + index)]),
        }
    }

    fn predict_quick(
        &self,
        heap: &NativeHeap<B>,
        (index, record, kind): Classified,
        views: &Views,
        (memory, epoch): (u64, u64),
    ) -> Option<(u64, Slot)> {
        let generation = self.memory.generation();
        let (backend, stamp) = match kind {
            Quick::Buffer {
                addr, size, key, ..
            } => {
                let cache =
                    (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
                let pool_chunks = self.pool_chunks.borrow_buffers();
                let b = self.quick_buffer(
                    record,
                    addr,
                    size,
                    &self.last_pool.borrow(),
                    pool_chunks.as_deref(),
                    cache.as_deref(),
                    crate::descriptor::freed_views(),
                )?;
                let words = b
                    .words
                    .or_else(|| self.backend.buffer_words(&b.buf, b.ptr, size));
                (words, Some(self.quick_stamp(record, memory, epoch, key)))
            }
            Quick::Nothing { .. }
                if !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record) =>
            {
                (self.backend.argument_words(&heap.heap, index), None)
            }
            _ => return None,
        };
        let address = heap.addresses.borrow().is_some();
        let stride =
            heap.strides.borrow().is_some() && index < baremetal_shader::emit::HEAP_VIEWS as usize;
        let words = (address || stride).then(|| self.quick_table_words(index, kind, views));
        Some((
            generation,
            Slot {
                words: SlotWords {
                    backend,
                    address: words.filter(|_| address).map(|w| w.0),
                    stride: words.filter(|_| stride).map(|w| [w.1, 0]),
                },
                stamp,
            },
        ))
    }

    fn compare_quick(&self, heap: &NativeHeap<B>, index: usize, expected: Slot) {
        let words = Self::quick_slot_words(
            index,
            expected.words.backend.and_then(|_| self.backend.argument_words(&heap.heap, index)),
            heap.addresses.borrow().as_deref(),
            heap.strides.borrow().as_deref(),
        );
        let actual = Slot {
            words,
            stamp: heap.mirrored.borrow().get(&index).cloned(),
        };
        if expected != actual {
            let differences = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(differences);
            if differences <= 64 {
                tracing::warn!(
                    differences,
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "BAREMETAL_QUICK_RUN: descriptor mirror differs"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::mirror_tests::Recording;
    use baremetal_backend::resources::{Format, TextureDesc};
    use crate::descriptor::{View, record};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use mirror_cache::PrepMode;

    /// Direct `run_quick_batch_promoted` parity: Cached replay, typed promote, Foreign/Empty, title cleanup.
    #[test]
    fn quick_run_prefix_cached_typed_foreign_empty_and_title_cleanup() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.cache_mirrors = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 6;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();

        // Slot 0: typed Placed buffer (Cached + typed OnceCell after materialize).
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        let typed_view = View::Placed(false, res, desc);
        record(heap.start, typed_view.clone());
        assert!(host.mirror(heap.start).unwrap());
        let binding = Binding {
            table_entries: vec![(0, N)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 0))], Some(&binding), None);
        let typed_rec = super::super::record_at(heap.start);
        let typed_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&typed_rec)
                .expect("typed CachedMirror"),
        );
        assert!(typed_hit.typed.get().is_some(), "seed must fill CachedMirror::typed");

        // Slot 1: plain texture SRV → Cached with title: None (clears stale title_views).
        let tex_key = 0xCACE_0001usize;
        let tex = host
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        host.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            heap.start + 32,
        );
        assert!(host.mirror(heap.start + 32).unwrap());
        let srv_rec = super::super::record_at(heap.start + 32);
        let srv_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&srv_rec)
                .expect("SRV CachedMirror"),
        );
        assert!(
            srv_hit.title.is_none(),
            "texture SRV cache entry must omit title_views"
        );

        // Stale title on slot 1; prior stamps lack STAMP_NO_* so empty-slot skip does not apply.
        heap.title_views
            .borrow_mut()
            .insert(1, (0x7000_0100, 256, Some(0xDEAD)));
        assert!(heap.title_views.borrow().get(&1).is_some());
        let prior = || {
            MirrorStamp::new(
                [0x11; 12],
                host.memory.generation(),
                host.resources_epoch.get(),
                false,
                false,
                false,
                None,
            )
        };
        assert!(!MirrorStamp::no_title(prior().flags_u8()));
        assert!(!MirrorStamp::no_image(prior().flags_u8()));
        if typed_hit.title.is_none() {
            heap.title_views
                .borrow_mut()
                .insert(0, (0x7000_0200, 128, Some(0xBEEF)));
        }
        if typed_hit.image.is_none() {
            heap.images.borrow_mut().of.insert(0, 0xBAD0);
        }
        heap.mirrored.borrow_mut().clear();
        heap.mirrored.borrow_mut().insert(0, prior());
        heap.mirrored.borrow_mut().insert(1, prior());
        heap.pending_mirror.borrow_mut().clear();
        heap.typed_pending.borrow_mut().set(1, true, false);
        assert!(
            heap.typed_pending.borrow().has_slot_metadata(1),
            "seed stale typed_pending metadata on slot 1"
        );
        heap.heap.borrow_mut().clear();

        let foreign = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            r
        };
        let empty = [0u8; 12];
        let cached_hits = vec![typed_hit.clone(), srv_hit.clone()];
        let entries = [
            (0usize, typed_rec, Quick::Cached(0)),
            (1, srv_rec, Quick::Cached(1)),
            (
                2,
                foreign,
                Quick::Nothing {
                    kind: Nothing::Foreign,
                    words: Some(([0; 8], 0)),
                },
            ),
            (
                3,
                empty,
                Quick::Nothing {
                    kind: Nothing::Empty,
                    words: Some(([0; 8], 0)),
                },
            ),
        ];
        let views = Views::new();
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let typed_before = host.typed_views();
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &cached_hits,
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::All,
        );
        assert_eq!(done, entries.len(), "prefix must consume the whole quick batch");
        assert!(
            heap.mirrored.borrow().contains_key(&0),
            "Cached typed must stamp slot 0"
        );
        assert!(
            heap.mirrored.borrow().contains_key(&1),
            "Cached SRV must stamp slot 1"
        );
        assert!(
            heap.heap.borrow().contains_key(&0),
            "typed promote must write the backend descriptor"
        );
        assert!(
            host.typed_views() > typed_before,
            "typed promote must bump typed_views"
        );
        assert!(
            heap.title_views.borrow().get(&1).is_none(),
            "Cached without title must clear stale title_views"
        );
        if typed_hit.title.is_none() {
            assert!(
                heap.title_views.borrow().get(&0).is_none(),
                "Cached without title must clear stale title on slot 0"
            );
        }
        if typed_hit.image.is_none() {
            assert!(
                heap.images.borrow().of.get(&0).is_none(),
                "Cached without image must clear stale images.of on slot 0"
            );
        }
        {
            let st = heap.mirrored.borrow();
            let f0 = st.get(&0).expect("Cached typed stamp").flags_u8();
            assert_eq!(MirrorStamp::no_title(f0), typed_hit.title.is_none());
            assert_eq!(MirrorStamp::no_image(f0), typed_hit.image.is_none());
            let f1 = st.get(&1).expect("Cached SRV stamp").flags_u8();
            assert!(MirrorStamp::no_title(f1), "Cached no-title must set STAMP_NO_TITLE");
            assert_eq!(MirrorStamp::no_image(f1), srv_hit.image.is_none());
        }
        assert!(
            !heap.typed_pending.borrow().has_slot_metadata(1),
            "Cached without pending must clear stale typed_pending metadata"
        );
        assert!(
            heap.typed_pending.borrow().is_empty(),
            "typed_pending must be empty after clear"
        );
        assert!(
            !heap.mirrored.borrow().contains_key(&2),
            "Foreign must remove stamp"
        );
        assert!(
            !heap.pending_mirror.borrow().contains_key(&2),
            "Non-view Foreign with cleared_zero must not churn pending_mirror"
        );
        assert!(
            heap.is_cleared_zero(2),
            "Non-view Foreign with no_aux must set cleared_zero"
        );
        assert!(
            !heap.mirrored.borrow().contains_key(&3),
            "Empty must remove stamp"
        );
        assert!(
            !heap.pending_mirror.borrow().contains_key(&3),
            "Empty zero record must not leave pending"
        );

        // Second pass with empty typed_pending: typed_nonempty stays clean (no spurious sets).
        heap.mirrored.borrow_mut().clear();
        heap.pending_mirror.borrow_mut().clear();
        heap.heap.borrow_mut().clear();
        assert!(heap.typed_pending.borrow().is_empty());
        let done2 = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &cached_hits,
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::All,
        );
        assert_eq!(done2, entries.len(), "second prefix must also consume the batch");
        assert!(
            heap.typed_pending.borrow().is_empty(),
            "empty typed_pending must stay clean across Cached remirror"
        );
        let _ = slots;
    }

    #[test]
    fn quick_run_buffer_and_nothing_clear_title_image_and_set_no_bits() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.entry_mode.set(EntryMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.follow_pool_views = false; // Buffer leaves no title → STAMP_NO_TITLE
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        const N: usize = 4;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let memory = host.memory.generation();
        let epoch = host.resources_epoch.get();
        let prior = || {
            MirrorStamp::new([0x22; 12], memory, epoch, false, false, false, None)
        };
        assert!(!MirrorStamp::no_title(prior().flags_u8()));
        assert!(!MirrorStamp::no_image(prior().flags_u8()));

        heap.mirrored.borrow_mut().insert(0, prior());
        heap.title_views
            .borrow_mut()
            .insert(0, (0x7000_0300, 64, Some(0x1111)));
        heap.images.borrow_mut().of.insert(0, 0xA11);
        heap.mirrored.borrow_mut().insert(1, prior());
        heap.title_views
            .borrow_mut()
            .insert(1, (0x7000_0400, 64, Some(0x2222)));
        heap.images.borrow_mut().of.insert(1, 0xB22);

        let buf_rec = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&1u32.to_le_bytes());
            r
        };
        let foreign = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            r
        };
        let entries = [
            (
                0usize,
                buf_rec,
                Quick::Buffer {
                    addr: 0x7000_0000,
                    size: 256,
                    key: None,
                    constant: true,
                    words: Some(([0; 8], 0)),
                },
            ),
            (
                1,
                foreign,
                Quick::Nothing {
                    kind: Nothing::Foreign,
                    words: Some(([0; 8], 0)),
                },
            ),
        ];
        let views = Views::new();
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &[],
            &views,
            (memory, epoch),
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done, entries.len());

        assert!(heap.title_views.borrow().get(&0).is_none());
        assert!(heap.images.borrow().of.get(&0).is_none());
        {
            let f = heap
                .mirrored
                .borrow()
                .get(&0)
                .expect("Buffer stamp")
                .flags_u8();
            assert!(MirrorStamp::no_title(f) && MirrorStamp::no_image(f));
            assert!(f & STAMP_QUICK_BUFFER != 0);
        }

        assert!(heap.title_views.borrow().get(&1).is_none());
        assert!(heap.images.borrow().of.get(&1).is_none());
        assert!(
            !heap.mirrored.borrow().contains_key(&1),
            "Nothing removes the stamp"
        );
        let _ = slots;
    }

    #[test]
    fn quick_run_nothing_on_empty_maps_matches_seeded_pending_insert() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.dense_entries = true;
        const N: usize = 3;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        assert!(heap.mirrored.borrow().is_empty());
        assert!(heap.pending_mirror.borrow().is_empty());
        let foreign = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&0xF00Du32.to_le_bytes());
            r
        };
        let empty = [0u8; 12];
        let view_foreign = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
            r[4..8].copy_from_slice(&0x1234u32.to_le_bytes());
            r
        };
        let entries = [
            (
                0usize,
                foreign,
                Quick::Nothing {
                    kind: Nothing::Foreign,
                    words: Some(([0; 8], 0)),
                },
            ),
            (
                1,
                empty,
                Quick::Nothing {
                    kind: Nothing::Empty,
                    words: Some(([0; 8], 0)),
                },
            ),
            (
                2,
                view_foreign,
                Quick::Nothing {
                    kind: Nothing::Foreign,
                    words: Some(([0; 8], 0)),
                },
            ),
        ];
        let views = Views::new();
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &[],
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done, entries.len());
        assert!(heap.mirrored.borrow().is_empty());
        assert!(
            !heap.pending_mirror.borrow().contains_key(&0),
            "Non-view Foreign with cleared_zero must not insert pending_mirror"
        );
        assert!(heap.is_cleared_zero(0));
        assert!(
            !heap.pending_mirror.borrow().contains_key(&1),
            "Empty zero record must not leave pending"
        );
        assert!(
            heap.pending_mirror.borrow().contains_key(&2),
            "VIEW_TAG Foreign must still insert pending"
        );
        let _ = slots;
    }

    #[test]
    fn quick_run_parallel_tables_bit_identical_to_serial_across_mixed_slots() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.cache_mirrors = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        // Seed two distinct CachedMirror entries (typed placed buffer + texture SRV).
        let mut seed_slots = [0u32; 16];
        let seed_heap = host
            .heap(HeapKind::Resource, seed_slots.as_mut_ptr() as u64, 2)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        record(seed_heap.start, View::Placed(false, res, desc));
        assert!(host.mirror(seed_heap.start).unwrap());
        let binding = Binding {
            table_entries: vec![(0, 2)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.materialize_typed_buffers(&[Some(Root::Table(seed_heap.clone(), 0))], Some(&binding), None);
        let typed_rec = super::super::record_at(seed_heap.start);
        let typed_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&typed_rec)
                .expect("typed CachedMirror"),
        );
        assert_ne!(typed_hit.address, [0; 8], "positive control: typed hit has non-zero address words");

        let tex_key = 0xCACE_0101usize;
        let tex = host
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        host.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            seed_heap.start + 32,
        );
        assert!(host.mirror(seed_heap.start + 32).unwrap());
        let srv_rec = super::super::record_at(seed_heap.start + 32);
        let srv_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&srv_rec)
                .expect("SRV CachedMirror"),
        );

        const N: usize = 320;
        assert!(N >= 256 && N >= PARALLEL_QUICK_TABLE_MIN);
        let mut slots_s = vec![0u32; 8 * N];
        let mut slots_p = vec![0u32; 8 * N];
        let heap_s = host
            .heap(HeapKind::Resource, slots_s.as_mut_ptr() as u64, N)
            .unwrap();
        let heap_p = host
            .heap(HeapKind::Resource, slots_p.as_mut_ptr() as u64, N)
            .unwrap();
        let addr_s = host.view_addresses(&heap_s).unwrap();
        let stride_s = host.view_strides(&heap_s).unwrap();
        let addr_p = host.view_addresses(&heap_p).unwrap();
        let stride_p = host.view_strides(&heap_p).unwrap();

        // Seed non-zero stale words and clear `cleared_zero` so every non-pre-cleared slot must
        // write through; keep `i % 8 == 7` pre-cleared to exercise the `already_zeroed` skip path.
        heap_s.cleared_zero.borrow_mut().fill(0);
        heap_p.cleared_zero.borrow_mut().fill(0);
        for i in 0..N {
            if i % 8 == 7 {
                heap_s.cleared_zero.borrow_mut()[i >> 6] |= 1u64 << (i & 63);
                heap_p.cleared_zero.borrow_mut()[i >> 6] |= 1u64 << (i & 63);
            } else {
                addr_s.write_at(8 * i, &[0xA5A5_5A5A; 8]);
                addr_p.write_at(8 * i, &[0xA5A5_5A5A; 8]);
                NativeHost::<Recording>::write_stride_words(&stride_s, i, 0x1357_2468, 0x2468_1357);
                NativeHost::<Recording>::write_stride_words(&stride_p, i, 0x1357_2468, 0x2468_1357);
            }
        }

        let foreign_rec = |i: usize| {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&(0xDEAD_0000u32 | i as u32).to_le_bytes());
            r
        };
        let empty = [0u8; 12];
        let entries: Vec<Classified> = (0..N)
            .map(|i| match i % 4 {
                0 => (i, typed_rec, Quick::Cached(0)),
                1 => (i, srv_rec, Quick::Cached(1)),
                2 => (
                    i,
                    empty,
                    Quick::Nothing {
                        kind: Nothing::Empty,
                        words: Some(([0; 8], 0)),
                    },
                ),
                _ => (
                    i,
                    foreign_rec(i),
                    Quick::Nothing {
                        kind: Nothing::Foreign,
                        words: Some(([0; 8], 0)),
                    },
                ),
            })
            .collect();
        assert!(is_strictly_increasing(&entries));

        let cached_hits = vec![typed_hit.clone(), srv_hit.clone()];
        let views = Views::new();
        let deps = (host.memory.generation(), host.resources_epoch.get());

        // Serial reference: chunks of 32 (< PARALLEL_QUICK_TABLE_MIN = 64) force inline serial path.
        let typed_before_s = host.typed_views();
        let mut done_s = 0;
        for chunk in entries.chunks(32) {
            done_s += host.run_quick_batch_promoted(
                &heap_s,
                chunk,
                &cached_hits,
                &views,
                deps,
                PrepMode::Off,
                TypedPromote::All,
            );
        }
        let typed_delta_s = host.typed_views() - typed_before_s;

        // Parallel path: single 320-slot call (>= PARALLEL_QUICK_TABLE_MIN) flushes via 6 helpers.
        let typed_before_p = host.typed_views();
        let done_p = host.run_quick_batch_promoted(
            &heap_p,
            &entries,
            &cached_hits,
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::All,
        );
        let typed_delta_p = host.typed_views() - typed_before_p;

        assert_eq!(done_s, N);
        assert_eq!(done_p, N);
        assert_eq!(typed_delta_s, typed_delta_p);
        assert_eq!(
            *heap_s.heap.borrow(),
            *heap_p.heap.borrow(),
            "backend descriptor slots must be bit-identical between serial and parallel runs"
        );
        // SAFETY: `addr_*` hold `>= 8 * N` dwords and `stride_*` hold `2 * HEAP_VIEWS` dwords.
        unsafe {
            let nviews = baremetal_shader::emit::HEAP_VIEWS as usize;
            let a_s = std::slice::from_raw_parts(addr_s.ptr().cast::<u32>(), 8 * N);
            let a_p = std::slice::from_raw_parts(addr_p.ptr().cast::<u32>(), 8 * N);
            assert_eq!(a_s, a_p, "address table dwords must be bit-identical");
            assert_eq!(&a_p[0..8], &typed_hit.address, "positive control: slot 0 wrote typed address");
            assert_eq!(&a_p[16..24], &[0u32; 8], "positive control: Empty slot 2 cleared stale words");
            assert_eq!(&a_p[24..32], &[0u32; 8], "positive control: Foreign slot 3 cleared stale words");

            let s_s = std::slice::from_raw_parts(stride_s.ptr().cast::<u32>(), N);
            let s_p = std::slice::from_raw_parts(stride_p.ptr().cast::<u32>(), N);
            assert_eq!(s_s, s_p, "stride dwords must be bit-identical");
            let im_s = std::slice::from_raw_parts(stride_s.ptr().cast::<u32>().add(nviews), N);
            let im_p = std::slice::from_raw_parts(stride_p.ptr().cast::<u32>().add(nviews), N);
            assert_eq!(im_s, im_p, "image metadata dwords must be bit-identical");
            assert_eq!(s_p[0], typed_hit.stride);
            assert_eq!(s_p[2], 0);
            assert_eq!(im_p[2], 0);
        }
        {
            let ms = heap_s.mirrored.borrow();
            let mp = heap_p.mirrored.borrow();
            let ps = heap_s.pending_mirror.borrow();
            let pp = heap_p.pending_mirror.borrow();
            for i in 0..N {
                assert_eq!(ms.get(&i), mp.get(&i), "mirrored stamp mismatch at slot {i}");
                assert_eq!(ps.get(&i), pp.get(&i), "pending_mirror mismatch at slot {i}");
            }
        }
        assert_eq!(
            *heap_s.cleared_zero.borrow(),
            *heap_p.cleared_zero.borrow(),
            "cleared_zero bitsets must be bit-identical"
        );
        let _ = (seed_slots, slots_s, slots_p);
    }

    #[test]
    fn quick_run_duplicate_indices_fail_closed_to_serial_order() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.cache_mirrors = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        let mut seed_slots = [0u32; 8];
        let seed_heap = host
            .heap(HeapKind::Resource, seed_slots.as_mut_ptr() as u64, 1)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        record(seed_heap.start, View::Placed(false, res, desc));
        assert!(host.mirror(seed_heap.start).unwrap());
        let typed_rec = super::super::record_at(seed_heap.start);
        let typed_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&typed_rec)
                .expect("typed CachedMirror"),
        );

        const N: usize = PARALLEL_QUICK_TABLE_MIN;
        let mut slots = vec![0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let addr_pages = host.view_addresses(&heap).unwrap();
        let stride_pages = host.view_strides(&heap).unwrap();
        heap.cleared_zero.borrow_mut().fill(0);

        let empty = [0u8; 12];
        let mut entries: Vec<Classified> = (0..N)
            .map(|i| (i, typed_rec, Quick::Cached(0)))
            .collect();
        // Duplicate slot 10: Cached(0) first, then Empty must win deterministically.
        entries.push((
            10,
            empty,
            Quick::Nothing {
                kind: Nothing::Empty,
                words: Some(([0; 8], 0)),
            },
        ));
        // Duplicate slot 40: make the first entry Empty, then append Cached(0) so Cached wins.
        entries[40] = (
            40,
            empty,
            Quick::Nothing {
                kind: Nothing::Empty,
                words: Some(([0; 8], 0)),
            },
        );
        entries.push((40, typed_rec, Quick::Cached(0)));

        assert!(entries.len() >= PARALLEL_QUICK_TABLE_MIN);
        assert!(
            !is_strictly_increasing(&entries),
            "duplicate indices must fail closed out of parallel table flush"
        );

        let cached_hits = vec![typed_hit.clone()];
        let views = Views::new();
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &cached_hits,
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done, entries.len());

        // SAFETY: `addr_pages` has `8 * N` dwords and `stride_pages` has `2 * HEAP_VIEWS` dwords.
        unsafe {
            let nviews = baremetal_shader::emit::HEAP_VIEWS as usize;
            let a = std::slice::from_raw_parts(addr_pages.ptr().cast::<u32>(), 8 * N);
            let s = std::slice::from_raw_parts(stride_pages.ptr().cast::<u32>(), N);
            let im = std::slice::from_raw_parts(stride_pages.ptr().cast::<u32>().add(nviews), N);
            assert_eq!(&a[80..88], &[0u32; 8], "slot 10: later Empty must overwrite earlier Cached");
            assert_eq!(s[10], 0);
            assert_eq!(im[10], 0);
            assert!(!heap.mirrored.borrow().contains_key(&10));

            assert_eq!(
                &a[320..328],
                &typed_hit.address,
                "slot 40: later Cached must overwrite earlier Empty"
            );
            assert_eq!(s[40], typed_hit.stride);
            assert_eq!(im[40], typed_hit.image_word);
            assert!(heap.mirrored.borrow().contains_key(&40));
        }
        let _ = (seed_slots, slots);
    }

    #[test]
    fn quick_run_clears_batch_ordered_even_when_typed_count_is_zero() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.descriptor_batch = descriptor_batch::Mode::On;
        host.entry_mode.set(EntryMode::Off);
        host.cache_mirrors = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        const N: usize = 4;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();

        // Seed a non-typed texture SRV CachedMirror.
        let tex_key = 0xCACE_B001usize;
        let tex = host
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        host.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            heap.start + 64,
        );
        assert!(host.mirror(heap.start + 64).unwrap());
        let srv_rec = super::super::record_at(heap.start + 64);
        let srv_hit = Rc::clone(
            host.mirror_cache
                .borrow()
                .get(&srv_rec)
                .expect("SRV CachedMirror"),
        );

        // Seed `typed_pending` on slots 0 and 1, then drain their `typed` bits so `typed_count == 0`
        // while `batch_ordered` stays populated (the exact permanent-poisoning state).
        {
            let mut tp = heap.typed_pending.borrow_mut();
            tp.set(0, true, false);
            tp.set(1, true, false);
            let mut drained = Vec::new();
            tp.drain_range(0, 2, &mut drained);
            assert_eq!(drained, vec![0, 1]);
            assert!(tp.is_empty(), "typed_count must be 0 after drain");
            assert!(tp.has_any_metadata(), "batch_ordered must still be tracked");
            assert!(tp.has_slot_metadata(0) && tp.has_slot_metadata(1));
        }

        // Overwrite slot 0 with Quick::Cached (non-typed) and slot 1 with Quick::Buffer.
        let buf_rec = {
            let mut r = [0u8; 12];
            r[0..4].copy_from_slice(&1u32.to_le_bytes());
            r
        };
        let entries = [
            (0usize, srv_rec, Quick::Cached(0)),
            (
                1usize,
                buf_rec,
                Quick::Buffer {
                    addr: 0x7000_0000,
                    size: 256,
                    key: None,
                    constant: true,
                    words: Some(([0; 8], 0)),
                },
            ),
        ];
        let cached_hits = vec![srv_hit];
        let views = Views::new();
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &cached_hits,
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done, 2);

        let tp = heap.typed_pending.borrow();
        assert!(!tp.has_slot_metadata(0), "Quick::Cached must clear stale batch_ordered when typed_count == 0");
        assert!(!tp.has_slot_metadata(1), "Quick::Buffer must clear stale batch_ordered when typed_count == 0");
        assert!(!tp.has_any_metadata(), "all batch_ordered bits must be cleared");
        let _ = slots;
    }

    #[test]
    fn cached_typed_skip_zero_reuses_typed_directly_without_pending() {
        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::Off);
        host.cache_mirrors = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 4;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        let typed_view = View::Placed(false, res, desc);

        // Seed `c.typed` via mirror + materialize.
        record(heap.start, typed_view);
        assert!(host.mirror(heap.start).unwrap());
        let binding_typed = Binding {
            table_entries: vec![(0, N)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 0))], Some(&binding_typed), None);
        let typed_rec = super::super::record_at(heap.start);
        let c = Rc::clone(host.mirror_cache.borrow().get(&typed_rec).expect("cached"));
        assert!(c.typed.get().is_some());
        // With `skip == 0` (matching raw `[gpu, 0, size]`), `cache_typed` marks `typed_raw_compat`.
        assert!(c.typed_raw_compat.get(), "skip == 0 matching raw words must mark typed_raw_compat");

        // Both `run_quick_batch_promoted` with `TypedPromote::None` and `cached_mirror(..., false)`
        // must write `c.typed` directly and leave `typed_pending` clear.
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let typed_before = host.typed_views();
        let views = Views::new();
        let done = host.run_quick_batch_promoted(
            &heap,
            &[(1, typed_rec, Quick::Cached(0))],
            &[c.clone()],
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done, 1);
        assert_eq!(host.typed_views(), typed_before + 1, "skip==0 must write c.typed under TypedPromote::None");
        assert!(!heap.typed_pending.borrow().contains(1), "skip==0 must not set typed_pending");
        assert!(heap.heap.borrow().contains_key(&1));

        // `cached_mirror` with `promote_typed = false` also reuses `c.typed` directly.
        assert!(host.cached_mirror(&heap, 2, typed_rec, deps.0, deps.1, false).is_ok());
        assert_eq!(host.typed_views(), typed_before + 2, "cached_mirror must reuse c.typed when skip==0");
        assert!(!heap.typed_pending.borrow().contains(2), "cached_mirror skip==0 must not set typed_pending");
        assert!(heap.heap.borrow().contains_key(&2));

        // Fail-closed control: when `typed_raw_compat` is false (`skip != 0`), `TypedPromote::None`
        // writes raw `c.entry` and sets `typed_pending`.
        c.typed_raw_compat.set(false);
        let done_raw = host.run_quick_batch_promoted(
            &heap,
            &[(3, typed_rec, Quick::Cached(0))],
            &[c],
            &views,
            deps,
            PrepMode::Off,
            TypedPromote::None,
        );
        assert_eq!(done_raw, 1);
        assert_eq!(host.typed_views(), typed_before + 2, "skip!=0 must not write c.typed under TypedPromote::None");
        assert!(heap.typed_pending.borrow().contains(3), "skip!=0 must keep lazy typed_pending");
        let _ = slots;
    }

    #[test]
    fn quick_nothing_foreign_skips_foreign_miss_when_cleared_zero_set() {
        use super::mirror_tests::Recording;
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.cache_mirrors = true;
        host.trace_mirrors = true;
        let mut slots = [0u32; 8 * 8];
        let heap = host.heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 8).unwrap();
        let deps = (host.memory.generation(), host.resources_epoch.get());
        let views = Views::new();

        // Slot 1 has no aux views -> will_set_cz == true -> sets cleared_zero and skips foreign_miss.
        let foreign_cz: [u8; 12] = [0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8];
        heap.clear_cleared_zero(1);
        let entries = [(
            1usize,
            foreign_cz,
            Quick::Nothing { kind: Nothing::Foreign, words: Some(([0; 8], 0)) },
        )];
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &[],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done, 1);
        assert!(heap.is_cleared_zero(1), "slot 1 must set cleared_zero");
        assert!(
            !host.foreign_miss.borrow().contains(&foreign_cz),
            "when will_set_cz && cleared_zero_skip_enabled(), quick_run must skip foreign_miss insert"
        );
        let _ = slots;
    }

    #[test]
    fn quick_cached_does_not_double_touch_already_observed_entry() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.cache_mirrors = true;
        host.trace_mirrors = true;
        let tex = Rc::new(77usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        host.register_texture(tex_key, &tex);
        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, 8).unwrap();
        record(start, View::Shader(tex_key, None));
        let rec = unsafe { record_loaded(start) };
        let deps = (host.memory.generation(), host.resources_epoch.get());
        assert!(host.mirror_record(&heap, 0, rec, deps.0, deps.1).unwrap());
        let c = host.mirror_cache.borrow().get(&rec).expect("cached texture SRV").clone();

        // Simulate parallel_hits having already touched `c.observed_frame`.
        let pre_touch = 42_000u64;
        c.observed_frame.set(pre_touch);
        let views = Views::new();
        let done = host.run_quick_batch_promoted(
            &heap,
            &[(1, rec, Quick::Cached(0))],
            &[c.clone()],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done, 1);
        assert_eq!(
            c.observed_frame.get(),
            pre_touch,
            "already-touched Quick::Cached entry must not be double-touched in quick_run"
        );

        // Positive control: an untouched entry (observed_frame == 0) gets touched once via borrowed cache.
        c.observed_frame.set(0);
        let done2 = host.run_quick_batch_promoted(
            &heap,
            &[(2, rec, Quick::Cached(0))],
            &[c.clone()],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done2, 1);
        assert_ne!(
            c.observed_frame.get(),
            0,
            "untouched Quick::Cached entry must still be touched"
        );
        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[test]
    fn quick_run_nothing_fixed_null_reuses_already_zeroed_and_live_stamp_blind_zeroes() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.cache_mirrors = true;
        let tex = Rc::new(91usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        host.register_texture(tex_key, &tex);

        const N: usize = 8;
        let mut slots = [0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, N).unwrap();
        let addr_pages = host.view_addresses(&heap).unwrap();
        let stride_pages = host.view_strides(&heap).unwrap();
        let deps = (host.memory.generation(), host.resources_epoch.get());

        // Seed slot 0 with a live texture view (non-zero side tables, cleared_zero == false).
        record(start, View::Shader(tex_key, None));
        let tex_rec = unsafe { record_loaded(start) };
        assert!(host.mirror_record(&heap, 0, tex_rec, deps.0, deps.1).unwrap());
        let cached = Rc::clone(host.mirror_cache.borrow().get(&tex_rec).expect("cached SRV"));
        addr_pages.write_at(0, &[0x1111_2222; 8]);
        NativeHost::<Recording>::write_stride_words(&stride_pages, 0, 16, 7);
        assert!(!heap.is_cleared_zero(0));

        // Seed slot 1 with a fixed_null direct_pool stamp (cleared_zero == true, side tables zero).
        let null_rec: [u8; 12] = [0x76, 0x56, 0x49, 0x45, 0xFE, 0xFF, 0xFF, 0xFF, 1, 0, 0, 0];
        let null_stamp = MirrorStamp::new_direct_pool(null_rec, [0; 16], deps.0, deps.1, true);
        heap.mirrored.borrow_mut().insert(1, null_stamp);
        heap.set_cleared_zero(1);
        assert!(heap.is_cleared_zero(1));

        // Overwrite slot 0 (live stamp -> Foreign, blind zero) and slot 1 (fixed_null -> Empty, already_zeroed).
        let foreign_rec: [u8; 12] = [0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8];
        let views = Views::new();
        let done = host.run_quick_batch_promoted(
            &heap,
            &[
                (0, foreign_rec, Quick::Nothing { kind: Nothing::Foreign, words: Some(([0; 8], 0)) }),
                (1, [0; 12], Quick::Nothing { kind: Nothing::Empty, words: Some(([0; 8], 0)) }),
            ],
            &[],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done, 2);
        assert!(!heap.mirrored.borrow().contains_key(&0));
        assert!(!heap.mirrored.borrow().contains_key(&1));
        assert!(heap.is_cleared_zero(0), "live stamp -> Foreign must set cleared_zero");
        assert!(heap.is_cleared_zero(1), "fixed_null -> Empty must keep cleared_zero");
        // SAFETY: `addr_pages` and `stride_pages` cover slots 0..N.
        unsafe {
            assert_eq!(addr_pages.ptr().cast::<[u32; 8]>().read(), [0; 8]);
            assert_eq!(stride_pages.ptr().cast::<u32>().read(), 0);
            assert_eq!(
                stride_pages
                    .ptr()
                    .cast::<u32>()
                    .add(baremetal_shader::emit::HEAP_VIEWS as usize)
                    .read(),
                0
            );
        }

        // Transition Foreign -> valid view (Quick::Cached): clears cleared_zero and restores stamp.
        let done2 = host.run_quick_batch_promoted(
            &heap,
            &[(0, tex_rec, Quick::Cached(0))],
            &[cached],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done2, 1);
        assert!(heap.mirrored.borrow().contains_key(&0));
        assert!(!heap.is_cleared_zero(0), "Foreign -> valid view must clear cleared_zero");

        // Transition valid view -> Empty: clears stamp and re-sets cleared_zero.
        let done3 = host.run_quick_batch_promoted(
            &heap,
            &[(0, [0; 12], Quick::Nothing { kind: Nothing::Empty, words: Some(([0; 8], 0)) })],
            &[],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done3, 1);
        assert!(!heap.mirrored.borrow().contains_key(&0));
        assert!(heap.is_cleared_zero(0), "valid view -> Empty must re-set cleared_zero");

        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[test]
    fn quick_buffer_blind_table_writes_match_expected_words_serial_and_deferred() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut host = NativeHost::new(Recording::default());
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7400_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3500_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.refresh_spans();
        host.release_generation.set(host.memory.generation());
        {
            let mut ec = host.entry_cache.borrow_mut();
            ec.generation = host.memory.generation();
            ec.freed_views = crate::descriptor::freed_views();
        }
        assert!(host.resolve_pool_cached(0x7400_0000, 256).unwrap().is_some());

        let count = PARALLEL_QUICK_TABLE_MIN + 4;
        let mut slots = vec![0u32; 8 * count];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, count)
            .unwrap();
        let addr_pages = host.view_addresses(&heap).expect("addr table");
        let stride_pages = host.view_strides(&heap).expect("stride table");
        // Seed non-zero junk to verify blind writes overwrite every dword on both serial & deferred paths.
        addr_pages.write_at(0, &[0xDEAD_BEEF; 8]);
        NativeHost::<Recording>::write_stride_words(&stride_pages, 0, 0xCAFE_BABE, 7);

        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let va = 0x7400_0000 + ((i % 16) as u64) * 256;
            record(heap.start + (i as u64) * 32, View::Constant(va, 256));
            let rec: [u8; 12] = unsafe { std::ptr::read((heap.start + (i as u64) * 32) as *const [u8; 12]) };
            let words = ([va as u32, (va >> 32) as u32, 256, 1, 0, 0, 0, 0], 16u32);
            entries.push((
                i,
                rec,
                Quick::Buffer {
                    addr: va,
                    size: 256,
                    key: None,
                    constant: true,
                    words: Some(words),
                },
            ));
        }

        let deps = (host.memory.generation(), host.resources_epoch.get());
        let views = Views::new();
        // Serial path (< PARALLEL_QUICK_TABLE_MIN): overwrites slot 0 blindly.
        let done_serial = host.run_quick_batch_promoted(
            &heap,
            &entries[..1],
            &[],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done_serial, 1);
        unsafe {
            assert_eq!(
                addr_pages.ptr().cast::<[u32; 8]>().read(),
                [0x7400_0000, 0, 256, 1, 0, 0, 0, 0]
            );
            assert_eq!(stride_pages.ptr().cast::<u32>().read(), 16);
            assert_eq!(
                stride_pages
                    .ptr()
                    .cast::<u32>()
                    .add(baremetal_shader::emit::HEAP_VIEWS as usize)
                    .read(),
                0
            );
        }

        // Deferred parallel path (>= PARALLEL_QUICK_TABLE_MIN): overwrites all entries cleanly.
        let done_deferred = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &[],
            &views,
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(done_deferred, count);
        let last = count - 1;
        let last_va = 0x7400_0000 + ((last % 16) as u64) * 256;
        unsafe {
            assert_eq!(
                addr_pages.ptr().cast::<u32>().add(8 * last).cast::<[u32; 8]>().read(),
                [last_va as u32, (last_va >> 32) as u32, 256, 1, 0, 0, 0, 0]
            );
            assert_eq!(stride_pages.ptr().cast::<u32>().add(last).read(), 16);
        }
        let _ = slots;
    }

    #[test]
    fn quick_run_resolves_more_than_four_pools_inline_and_clears_nothing_typed_pending() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.quick_run = Switch::new(PrepMode::On);
        host.remirror_fast = Switch::new(PrepMode::On);
        host.entry_mode.set(EntryMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.cache_mirrors = true;

        // Map 8 distinct pools (2x POOL_WAYS = 4) and keep `last_pool` completely cold.
        for p in 0..8usize {
            host.memory.mapped(
                0x7000_0000 + (p << 20),
                65536,
                &PoolInfo {
                    id: 100 + p,
                    base: 0x3000_0000 + (p << 20),
                    len: 65536,
                    memory_entry: None,
                },
                0,
            );
        }
        host.release_generation.set(host.memory.generation());
        assert_eq!(host.last_pool.borrow().generation, u64::MAX);

        const N: usize = 18;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let mut entries = Vec::with_capacity(N);
        for i in 0..16usize {
            let p = i % 8;
            let addr = (0x7000_0000 + (p << 20) + i * 256) as u64;
            record(heap.start + i as u64 * 32, View::Constant(addr, 256));
            let rec = super::super::record_at(heap.start + i as u64 * 32);
            entries.push((
                i,
                rec,
                Quick::Buffer {
                    addr,
                    size: 256,
                    key: None,
                    constant: true,
                    words: Some(([addr as u32, (addr >> 32) as u32, 256, 1, 0, 0, 0, 0], 4)),
                },
            ));
        }
        // Seed stale `typed_pending` on slots 16 and 17, then overwrite with Foreign & Empty.
        heap.typed_pending.borrow_mut().set(16, true, true);
        heap.typed_pending.borrow_mut().set(17, true, false);
        assert!(heap.typed_pending.borrow().has_slot_metadata(16));
        assert!(heap.typed_pending.borrow().has_slot_metadata(17));
        let foreign_rec: [u8; 12] = [0xDE, 0xAD, 0xBE, 0xEF, 9, 8, 7, 6, 5, 4, 3, 2];
        entries.push((
            16,
            foreign_rec,
            Quick::Nothing { kind: Nothing::Foreign, words: Some(([0; 8], 0)) },
        ));
        entries.push((
            17,
            [0u8; 12],
            Quick::Nothing { kind: Nothing::Empty, words: Some(([0; 8], 0)) },
        ));

        let deps = (host.memory.generation(), host.resources_epoch.get());
        let done = host.run_quick_batch_promoted(
            &heap,
            &entries,
            &[],
            &Views::new(),
            deps,
            PrepMode::On,
            TypedPromote::None,
        );
        assert_eq!(
            done, N,
            "all 16 buffers across 8 pools + 2 Nothing slots must finish in ONE prefix pass"
        );
        let backend = heap.heap.borrow();
        for i in 0..16usize {
            let p = i % 8;
            let want_gpu = 0x3000_0000 + (p << 20) + i * 256;
            assert_eq!(backend.get(&i), Some(&(want_gpu, 256)), "pool {p} slot {i} GPU mismatch");
            assert!(!heap.is_cleared_zero(i));
        }
        assert_eq!(
            host.entry_cache.borrow().map.len(),
            16,
            "inline pool resolution must populate entry_cache for all 16 tickets"
        );
        assert!(
            !heap.typed_pending.borrow().has_slot_metadata(16),
            "Quick::Nothing Foreign must clear stale typed_pending metadata"
        );
        assert!(
            !heap.typed_pending.borrow().has_slot_metadata(17),
            "Quick::Nothing Empty must clear stale typed_pending metadata"
        );
        assert!(heap.typed_pending.borrow().is_empty());
        let _ = slots;
    }
}
