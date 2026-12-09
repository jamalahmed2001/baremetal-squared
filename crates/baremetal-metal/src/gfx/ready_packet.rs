//! Publish the bounded raw slots and Metal leases of a ready segment (#745).

use super::{
    Descriptor, Heap, OwnedPassPacket, SealedHeap, SealedHeaps, Texture, encode_worker,
    owned_packet, resource_id,
};
#[cfg(test)]
use crate::backend::BarrierBefore;
use crate::backend::{ComputeBackend, HeapAccess, Heaps};
use crate::encode_stats::{self, Fallback};
use crate::frame_time::{self, Metric};
use crate::metal::{Buffer, Metal, Queue};
use crate::packet_backing::{self, Lease};
use crate::resources::{
    BlitOp, BufferEntry, HeapKind, Pass, PassSubmission, ResourceBackend, SubmitFailure,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSObjectProtocol;
use objc2_metal::{MTLBuffer, MTLResource, MTLSamplerState, MTLTexture};
use baremetal_core::fast_hash::FxHashMap;
use std::rc::Rc;
use std::sync::OnceLock;

const MAX_SLOTS: usize = 16_384;
const MAX_PASSES: usize = 64;
const MAX_FULL_RESOURCE_HEAP: usize = 1024;
const MAX_SAMPLER_HEAP: usize = 2048;

#[cfg(test)]
thread_local! {
    static BASELINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PREVIOUS_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn widened() -> bool {
    #[cfg(test)]
    {
        !BASELINE.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

fn previous_worker() -> bool {
    #[cfg(test)]
    {
        PREVIOUS_WORKER.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Check,
    Worker,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::METAL_ENCODE_WORKER
            .var()
            .as_deref()
        {
            Ok("check") => Mode::Check,
            Ok("1") => Mode::Worker,
            _ => Mode::Off,
        }
    })
}

pub(super) fn worker_enabled() -> bool {
    mode() == Mode::Worker
}

pub(super) fn preparation_enabled(metal: &Metal) -> bool {
    mode() != Mode::Off
        && !metal.trace_fails
        && metal.pass_timing.is_none()
        && metal.gate_stats.is_none()
}

pub(super) fn ordered_reason(metal: &Metal) -> Fallback {
    if mode() == Mode::Off {
        Fallback::Disabled
    } else if !preparation_enabled(metal) {
        Fallback::Diagnostics
    } else {
        Fallback::Control
    }
}

pub(super) fn admit(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
    needs_work_mark: bool,
) -> Result<Result<(), SubmitFailure>, Fallback> {
    if !preparation_enabled(metal) {
        return Err(ordered_reason(metal));
    }
    #[cfg(not(test))]
    if mode() == Mode::Worker {
        return admit_live_worker(metal, queue, work);
    }
    if !metal.guest.pending.borrow().is_empty() {
        return Err(Fallback::Descriptor);
    }
    let (packet, compared, differences) = publish(metal, work)?;
    frame_time::count(Metric::EncodePacketChecked, compared);
    frame_time::count(Metric::EncodePacketDiff, differences);
    if differences != 0 {
        tracing::warn!(
            compared,
            differences,
            "ready encode packet differs from ordered"
        );
        return Err(Fallback::Difference);
    }
    if mode() == Mode::Check {
        return Err(Fallback::Check);
    }
    let commands = if frame_time::enabled() {
        encode_stats::commands(work)
    } else {
        0
    };
    // The caller retries refused fence actions and pays uncommitted fills. It can also need a
    // work mark for write tracking. Acknowledge CPU commit for these packets without waiting on GPU.
    let acknowledge_commit = needs_work_mark
        || !work.waits.is_empty()
        || !work.signals.is_empty()
        || work.passes.iter().any(|pass| {
            matches!(pass, Pass::Blit(ops) if ops.iter().any(|op| matches!(op, BlitOp::Fill { .. })))
        });
    encode_worker::enqueue(metal, queue, packet, commands, acknowledge_commit)
}

/// Fast zero-copy live-heap admission for `BAREMETAL_METAL_ENCODE_WORKER=1`:
/// - Borrows live residency-set heaps (`borrow_live_heap`) with zero 167k-slot copy or per-submit
///   `MTLResidencySet` creation (synchronized with `Heap::commit_set` via `set_lock` + ordered drain).
/// - Admits direct and indirect compute/render/blit/ambient/clear passes WITH `MERGE_DRAWS=1` and
///   `BAREMETAL_GUEST_DESCRIPTORS=1` (`metal.guest.pending` moved straight to the worker).
/// - Enqueues asynchronously (`acknowledge_commit = false`) so the calling thread releases the
///   `TITLE` lock immediately while Metal encodes on the background P-core worker.
#[allow(dead_code)]
pub(super) fn admit_live_worker(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
) -> Result<Result<(), SubmitFailure>, Fallback> {
    if !metal.residency_sets {
        return Err(Fallback::Generation);
    }
    let mut backing = Backing {
        metal,
        leases: FxHashMap::default(),
    };
    let mut live_map: FxHashMap<HeapKey, SealedHeap> = FxHashMap::default();
    let mut last_pair: Option<(Option<HeapKey>, Option<HeapKey>, SealedHeaps)> = None;
    let mut borrow_heaps = |heaps: &Heaps<'_, Metal>| -> Result<SealedHeaps, Fallback> {
        let rk = heaps.resource.map(std::ptr::from_ref);
        let sk = heaps.sampler.map(std::ptr::from_ref);
        if let Some((lr, ls, ref sealed)) = last_pair
            && lr == rk
            && ls == sk
        {
            return Ok(sealed.clone());
        }
        let mut borrow_one = |heap: Option<&Heap>| -> Result<Option<SealedHeap>, Fallback> {
            let Some(heap) = heap else { return Ok(None) };
            let key = std::ptr::from_ref(heap);
            if let Some(existing) = live_map.get(&key) {
                return Ok(Some(existing.clone()));
            }
            let live = metal.borrow_live_heap(heap).ok_or(Fallback::Generation)?;
            live_map.insert(key, live.clone());
            Ok(Some(live))
        };
        let resource = borrow_one(heaps.resource)?;
        let sampler = borrow_one(heaps.sampler)?;
        let sealed = SealedHeaps::new(resource, sampler).map_err(|_| Fallback::Descriptor)?;
        last_pair = Some((rk, sk, sealed.clone()));
        Ok(sealed)
    };

    let mut heaps_by_pass: Vec<Vec<SealedHeaps>> = Vec::with_capacity(work.passes.len());
    for pass in work.passes {
        match pass {
            Pass::Compute(cmds) => {
                let mut per_cmd = Vec::with_capacity(cmds.len());
                for c in *cmds {
                    if c.root.has_tables() {
                        return Err(Fallback::MutableRootArgs);
                    }
                    for &buf in &c.resources {
                        if !backing.buffer(buf) {
                            return Err(Fallback::Backing);
                        }
                    }
                    if let Some((buf, _)) = c.indirect
                        && !backing.buffer(buf)
                    {
                        return Err(Fallback::Backing);
                    }
                    if let Some((buf, _, _)) = c.count
                        && !backing.buffer(buf)
                    {
                        return Err(Fallback::Backing);
                    }
                    per_cmd.push(borrow_heaps(&c.heaps)?);
                }
                heaps_by_pass.push(per_cmd);
            }
            Pass::Render(pass) => {
                for target in &pass.color {
                    if !backing.transfer_texture(target.texture) {
                        return Err(Fallback::Backing);
                    }
                }
                if let Some(depth) = &pass.depth
                    && !backing.transfer_texture(depth.texture)
                {
                    return Err(Fallback::Backing);
                }
                let mut per_cmd = Vec::with_capacity(pass.draws.len());
                for draw in &pass.draws {
                    if draw.root.has_tables()
                        || draw.fragment_root.as_ref().is_some_and(|r| r.has_tables())
                        || draw.object_root.as_ref().is_some_and(|r| r.has_tables())
                    {
                        return Err(Fallback::MutableRootArgs);
                    }
                    for &(_, buffer, _) in &draw.vertex_buffers {
                        if !backing.buffer(buffer) {
                            return Err(Fallback::Backing);
                        }
                    }
                    if let Some((buffer, _)) = draw.index_buffer
                        && !backing.buffer(buffer)
                    {
                        return Err(Fallback::Backing);
                    }
                    if let Some((buf, _)) = draw.indirect
                        && !backing.buffer(buf)
                    {
                        return Err(Fallback::Backing);
                    }
                    if let Some((buf, _, _)) = draw.count
                        && !backing.buffer(buf)
                    {
                        return Err(Fallback::Backing);
                    }
                    for &buf in &draw.resources {
                        if !backing.buffer(buf) {
                            return Err(Fallback::Backing);
                        }
                    }
                    per_cmd.push(borrow_heaps(&draw.heaps)?);
                }
                heaps_by_pass.push(per_cmd);
            }
            Pass::Blit(ops) => {
                for op in ops {
                    let ok = match op {
                        BlitOp::Copy { src, dst, len } => {
                            backing.range(*src, *len) && backing.range(*dst, *len)
                        }
                        BlitOp::Fill { dst, len, .. } => backing.range(*dst, *len),
                        BlitOp::CopyBufferToTexture { src, dst, len, .. } => {
                            backing.range(*src, *len) && backing.transfer_texture(dst)
                        }
                        BlitOp::CopyTextureToBuffer { src, dst, len, .. } => {
                            backing.transfer_texture(src) && backing.range(*dst, *len)
                        }
                        BlitOp::CopyTexture { src, dst, .. } => {
                            backing.transfer_texture(src) && backing.transfer_texture(dst)
                        }
                        BlitOp::CopyDepthPlane { texture, color, .. } => {
                            backing.transfer_texture(texture) && backing.transfer_texture(color)
                        }
                    };
                    if !ok {
                        return Err(Fallback::Backing);
                    }
                }
                heaps_by_pass.push(Vec::new());
            }
            Pass::Ambient(a) => {
                if !backing.transfer_texture(&a.image)
                    || a.depth
                        .as_ref()
                        .is_some_and(|d| !backing.transfer_texture(d))
                {
                    return Err(Fallback::Backing);
                }
                heaps_by_pass.push(Vec::new());
            }
            Pass::ClearColorRects { target, .. } => {
                if !backing.transfer_texture(target) {
                    return Err(Fallback::Backing);
                }
                heaps_by_pass.push(Vec::new());
            }
            Pass::Upscale(_) => return Err(Fallback::PassKind),
        }
    }

    let packet = OwnedPassPacket::capture_ready_with_metal(Some(metal), work, heaps_by_pass, backing.leases)
        .map_err(|_| Fallback::Backing)?;
    let guest_pending = metal.guest.pending.take();
    let commands = if frame_time::enabled() {
        encode_stats::commands(work)
    } else {
        0
    };
    encode_worker::enqueue_with_guest(metal, queue, packet, guest_pending, commands, false)
}

struct Command<'a> {
    heaps: &'a Heaps<'a, Metal>,
    access: HeapAccess<'a>,
    resources: &'a [&'a Buffer],
}

struct Generation<'a> {
    heap: &'a Heap,
    /// Slot indices; sorted+dedup'd once before sealing.
    slots: Vec<usize>,
}

type HeapKey = *const Heap;

fn texture_owned(texture: &Texture) -> bool {
    texture_buffer_ref(&texture.tex).is_none()
}

fn texture_buffer_ref(
    texture: &Retained<ProtocolObject<dyn MTLTexture>>,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    if let Some(buffer) = texture.buffer() {
        return Some(buffer);
    }
    let mut parent = texture.parentTexture()?;
    loop {
        if let Some(buffer) = parent.buffer() {
            return Some(buffer);
        }
        parent = parent.parentTexture()?;
    }
}

pub(super) fn texture_buffer(
    mut texture: Retained<ProtocolObject<dyn MTLTexture>>,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    loop {
        if let Some(buffer) = texture.buffer() {
            return Some(buffer);
        }
        texture = texture.parentTexture()?;
    }
}

struct Backing<'a> {
    metal: &'a Metal,
    leases: FxHashMap<usize, Lease>,
}

impl Backing<'_> {
    fn retain(&mut self, id: usize) -> Option<&Lease> {
        use std::collections::hash_map::Entry;
        Some(match self.leases.entry(id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.metal.packet_backing.borrow().retain(id)?),
        })
    }

    fn buffer(&mut self, buffer: &Buffer) -> bool {
        buffer.packet_owned
            || self
                .retain(packet_backing::allocation_id(&buffer.buf))
                .is_some()
    }

    fn range(&mut self, (buffer, address): (&Buffer, *const u8), len: usize) -> bool {
        (address as usize)
            .checked_sub(buffer.base as usize)
            .and_then(|offset| offset.checked_add(len))
            .is_some_and(|end| end <= buffer.buf.length())
            && self.buffer(buffer)
    }

    fn transfer_texture(&mut self, texture: &Texture) -> bool {
        if let Some(buffer) = texture.tex.buffer() {
            return !previous_worker()
                && self
                    .retain(packet_backing::allocation_id(&buffer))
                    .is_some();
        }
        let Some(parent) = texture.tex.parentTexture() else {
            return true;
        };
        texture_buffer(parent).is_none_or(|buffer| {
            !previous_worker()
                && self
                    .retain(packet_backing::allocation_id(&buffer))
                    .is_some()
        })
    }
}

/// Validate the retained resource and any texture view independently of the descriptor words.
fn validate_described_resource(
    entry: &Descriptor,
    known_backing: impl FnOnce(usize) -> bool,
) -> Result<(), Fallback> {
    let (resource, view) = entry.keep.as_deref().ok_or(Fallback::Descriptor)?;
    if let Some(view) = view {
        let buffer = view.buffer().ok_or(Fallback::Backing)?;
        let allocation = ProtocolObject::<dyn MTLResource>::from_ref(&*buffer);
        if !std::ptr::eq(allocation, &**resource)
            || !known_backing(std::ptr::from_ref(allocation) as usize)
        {
            return Err(Fallback::Backing);
        }
        let offset = entry.words[0]
            .checked_sub(buffer.gpuAddress())
            .ok_or(Fallback::Descriptor)?;
        let size = u64::from(entry.words[2] as u32);
        if size == 0
            || offset
                .checked_add(size)
                .is_none_or(|end| end > buffer.length() as u64)
            || entry.words[1] != resource_id(view.gpuResourceID())
        {
            return Err(Fallback::Descriptor);
        }
        return Ok(());
    }
    if entry.words[0] != 0 || !resource.respondsToSelector(objc2::sel!(textureType)) {
        return Err(Fallback::Descriptor);
    }
    // SAFETY: Metal resources answering textureType here come from a texture descriptor.
    let texture: Retained<ProtocolObject<dyn MTLTexture>> =
        unsafe { Retained::cast_unchecked(resource.clone()) };
    if resource_id(texture.gpuResourceID()) != entry.words[1] {
        return Err(Fallback::Descriptor);
    }
    if let Some(buffer) = texture_buffer(texture)
        && !known_backing(packet_backing::allocation_id(&buffer))
    {
        return Err(Fallback::Backing);
    }
    Ok(())
}

fn commands<'a>(
    pass: &'a Pass<'a, Metal>,
    backing: &mut Backing<'_>,
) -> Result<Vec<Command<'a>>, Fallback> {
    let owned = match pass {
        Pass::Compute(work)
            if work
                .iter()
                .all(|c| c.indirect.is_none() && c.count.is_none()) =>
        {
            work.iter()
                .map(|c| Command {
                    heaps: &c.heaps,
                    access: c.heap_access,
                    resources: &c.resources,
                })
                .collect()
        }
        Pass::Render(pass) => {
            if !pass
                .color
                .iter()
                .all(|target| texture_owned(target.texture))
                || !pass
                    .depth
                    .as_ref()
                    .is_none_or(|target| texture_owned(target.texture))
            {
                return Err(Fallback::Backing);
            }
            if pass.draws.iter().any(|draw| {
                draw.indirect.is_some() || draw.count.is_some() || draw.object_root.is_some()
            }) {
                return Err(Fallback::PassKind);
            }
            for draw in &pass.draws {
                if !draw
                    .vertex_buffers
                    .iter()
                    .all(|&(_, buffer, _)| backing.buffer(buffer))
                    || !draw
                        .index_buffer
                        .is_none_or(|(buffer, _)| backing.buffer(buffer))
                {
                    return Err(Fallback::Backing);
                }
            }
            pass.draws
                .iter()
                .map(|d| Command {
                    heaps: &d.heaps,
                    access: d.heap_access,
                    resources: &d.resources,
                })
                .collect()
        }
        Pass::ClearColorRects { target, .. } => {
            if !texture_owned(target) {
                return Err(Fallback::Backing);
            }
            Vec::new()
        }
        Pass::Blit(ops) => {
            for op in ops {
                let (leased, fallback) = match op {
                    BlitOp::CopyTexture { src, dst, .. } => (
                        backing.transfer_texture(src) && backing.transfer_texture(dst),
                        Fallback::Backing,
                    ),
                    BlitOp::Copy { src, dst, len } if widened() => (
                        backing.range(*src, *len) && backing.range(*dst, *len),
                        Fallback::Backing,
                    ),
                    BlitOp::CopyBufferToTexture { src, dst, len, .. } if widened() => (
                        backing.range(*src, *len) && backing.transfer_texture(dst),
                        Fallback::Backing,
                    ),
                    BlitOp::CopyTextureToBuffer { src, dst, len, .. } if widened() => (
                        backing.transfer_texture(src) && backing.range(*dst, *len),
                        Fallback::Backing,
                    ),
                    BlitOp::CopyDepthPlane { texture, color, .. } if !previous_worker() => (
                        backing.transfer_texture(texture) && backing.transfer_texture(color),
                        Fallback::Backing,
                    ),
                    BlitOp::Fill { dst, len, .. } if !previous_worker() => {
                        (backing.range(*dst, *len), Fallback::Backing)
                    }
                    _ => (false, Fallback::PassKind),
                };
                if !leased {
                    return Err(fallback);
                }
            }
            Vec::new()
        }
        _ => return Err(Fallback::PassKind),
    };
    Ok(owned)
}

/// Open a generation only when the native ready segment proved offset-based root arguments.
/// The worker resolves shared fence epochs in FIFO order at encode time.
fn publish(
    metal: &Metal,
    work: &PassSubmission<'_, Metal>,
) -> Result<(OwnedPassPacket, u64, u64), Fallback> {
    if previous_worker() {
        if !work.signals.is_empty() {
            return Err(Fallback::Signal);
        }
        if !work
            .waits
            .iter()
            .all(|(fence, value)| fence.packet_wait_ready(*value))
        {
            return Err(Fallback::Wait);
        }
    }
    if work.passes.is_empty() && work.waits.is_empty() && work.signals.is_empty() {
        return Err(Fallback::Control);
    }
    if work.passes.len() > MAX_PASSES {
        return Err(Fallback::PacketLimit);
    }
    let mut backing = Backing {
        metal,
        leases: FxHashMap::default(),
    };
    let commands: Vec<Vec<Command<'_>>> = work
        .passes
        .iter()
        .map(|pass| commands(pass, &mut backing))
        .collect::<Result<_, _>>()?;
    let mut sources: FxHashMap<usize, &Buffer> = FxHashMap::default();
    let mut plans: FxHashMap<HeapKey, Generation<'_>> = FxHashMap::default();
    for command in commands.iter().flatten() {
        if let Some(heap) = command.heaps.sampler {
            if !widened() || heap.kind != HeapKind::Sampler || heap.count > MAX_SAMPLER_HEAP {
                return Err(Fallback::Sampler);
            }
            plans
                .entry(std::ptr::from_ref(heap))
                .or_insert_with(|| Generation {
                    heap,
                    slots: (0..heap.count).collect(),
                });
        }
        for &buffer in command.resources {
            if !backing.buffer(buffer) {
                return Err(Fallback::Backing);
            }
            sources.insert(metal.buffer_allocation_identity(buffer), buffer);
        }
        if let Some(heap) = command.heaps.resource {
            if heap.kind != HeapKind::Resource {
                return Err(Fallback::Descriptor);
            }
            if command.access.all_stages != 0 && (!widened() || heap.count > MAX_FULL_RESOURCE_HEAP)
            {
                return Err(Fallback::Bounds);
            }
            let plan = plans
                .entry(std::ptr::from_ref(heap))
                .or_insert_with(|| Generation {
                    heap,
                    slots: Vec::new(),
                });
            if command.access.all_stages != 0 {
                plan.slots.extend(0..heap.count);
            }
            for range in command.access.ranges {
                if range.end > heap.count || range.end > MAX_SLOTS || range.start >= range.end {
                    return Err(Fallback::Bounds);
                }
                plan.slots.extend(range.start..range.end);
            }
        } else if command.access.all_stages != 0 || !command.access.ranges.is_empty() {
            return Err(Fallback::Bounds);
        }
    }
    for plan in plans.values_mut() {
        plan.slots.sort_unstable();
        plan.slots.dedup();
    }
    // Cap the total addressable table space as well as each individual heap.
    let extent = |plan: &Generation<'_>| plan.slots.last().map_or(1, |n| n + 1);
    if plans.values().map(extent).sum::<usize>() > MAX_SLOTS {
        return Err(Fallback::Bounds);
    }
    let mut compared = 0;
    let mut differences = 0;
    let mut sealed: FxHashMap<HeapKey, SealedHeap> = FxHashMap::default();
    for (key, plan) in plans {
        let mut sampler_ids = Vec::new();
        let generation = if plan.heap.kind == HeapKind::Sampler {
            let heap = metal
                .create_heap_as(HeapKind::Sampler, extent(&plan), true)
                .map_err(|_| Fallback::Generation)?;
            let cache = metal.samplers.borrow();
            for &index in &plan.slots {
                let entry = plan.heap.capture_descriptor(index);
                if entry.words == [0; 3] {
                    continue;
                }
                let [id, second, bias] = entry.words;
                if second != 0
                    || bias > u64::from(u32::MAX)
                    || !cache
                        .iter()
                        .any(|(_, sampler)| resource_id(sampler.gpuResourceID()) == id)
                {
                    return Err(Fallback::Sampler);
                }
                sampler_ids.push(id);
                metal.write_descriptor(&heap, index, &entry);
            }
            heap
        } else {
            let mut entries = Vec::new();
            let mut textures = Vec::new();
            for &index in &plan.slots {
                let words = plan.heap.argument_words(index);
                let allocation = plan.heap.argument_allocation(index);
                if words == [0; 3] && allocation.is_none() {
                    continue;
                }
                if words[1] != 0 || plan.heap.read_only.borrow().contains(&index) {
                    if !widened() {
                        return Err(Fallback::Descriptor);
                    }
                    let entry = plan.heap.capture_descriptor(index);
                    validate_described_resource(&entry, |id| {
                        sources.contains_key(&id) || backing.retain(id).is_some()
                    })?;
                    textures.push((index, entry));
                    continue;
                }
                let allocation = allocation.ok_or(Fallback::Backing)?;
                let buffer = if let Some(buffer) = sources.get(&allocation) {
                    owned_packet::snapshot_buffer(buffer)
                } else if widened() {
                    let buf = backing
                        .retain(allocation)
                        .ok_or(Fallback::Backing)?
                        .buffer
                        .clone();
                    Buffer {
                        base: buf.contents().as_ptr().cast(),
                        buf,
                        pool: false,
                        packet_owned: true,
                        root_table: false,
                        _compute_pool_range: None,
                        gpu: Default::default(),
                        resident: Default::default(),
                        views: Default::default(),
                    }
                } else {
                    return Err(Fallback::Backing);
                };
                let offset = usize::try_from(
                    words[0]
                        .checked_sub(metal.gpu_address(&buffer, buffer.base))
                        .ok_or(Fallback::Descriptor)?,
                )
                .map_err(|_| Fallback::Descriptor)?;
                let size = u32::try_from(words[2]).map_err(|_| Fallback::Descriptor)?;
                if size == 0
                    || offset
                        .checked_add(size as usize)
                        .ok_or(Fallback::Descriptor)?
                        > buffer.buf.length()
                {
                    return Err(Fallback::Descriptor);
                }
                entries.push(BufferEntry {
                    index,
                    address: buffer.base.wrapping_add(offset),
                    buffer: Rc::new(buffer),
                    size,
                });
            }
            let heap = metal
                .writable_raw_generation(extent(&plan), &entries)
                .map_err(|_| Fallback::Generation)?;
            for (index, entry) in textures {
                metal.write_descriptor(heap.heap(), index, &entry);
            }
            heap.into_heap()
        };
        let address = metal.heap_address(&generation, 0);
        let generation = metal
            .seal_heap(generation)
            .map_err(|_| Fallback::Generation)?;
        compared += 1;
        differences += u64::from(generation.entry_gpu_address(0) != Some(address));
        for id in sampler_ids {
            compared += 1;
            differences += u64::from(!generation.retains_sampler(id));
        }
        for index in plan.slots {
            compared += 1;
            differences += u64::from(
                generation.descriptor_words(index) != Some(plan.heap.argument_words(index))
                    || generation.slot_allocation(index)
                        != plan
                            .heap
                            .argument_allocation(index)
                            .map(|id| (id, plan.heap.read_only.borrow().contains(&index))),
            );
        }
        sealed.insert(key, generation);
    }
    let generations = commands
        .iter()
        .map(|pass| {
            pass.iter()
                .map(|command| {
                    let resource = command
                        .heaps
                        .resource
                        .map(|heap| sealed[&std::ptr::from_ref(heap)].clone());
                    let sampler = command
                        .heaps
                        .sampler
                        .map(|heap| sealed[&std::ptr::from_ref(heap)].clone());
                    SealedHeaps::new(resource, sampler)
                        .expect("validated descriptor generation kinds")
                })
                .collect()
        })
        .collect();
    let mut packet = OwnedPassPacket::capture_ready(work, generations, backing.leases)
        .map_err(|_| Fallback::Backing)?;
    let (checked, different) = packet.compare_ready(work);
    let (tables_checked, tables_different) = packet.freeze_root_tables(metal)?;
    Ok((
        packet,
        compared + checked + tables_checked,
        differences + different + tables_different,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Dispatch, HeapRange, RootArgs};
    use crate::metal::Pipeline;
    use crate::resources::{GraphicsBackend, HeapKind};
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDevice, MTLLibrary};

    #[test]
    fn raw_publisher_checks_leases_and_worker_commits_before_following_signal() {
        let _flight = super::super::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                #include <metal_stdlib>
                using namespace metal;
                struct Entry { device uint *data; ulong unused; ulong size; };
                kernel void write_value(constant Entry *heap [[buffer(0)]],
                                        constant uint &value [[buffer(2)]]) {
                    heap[0].data[0] = value;
                }
            "#,
                ),
                None,
            )
            .unwrap();
        let shader = library
            .newFunctionWithName(&NSString::from_str("write_value"))
            .unwrap();
        let pipeline = Pipeline(metal
                .dev
                .newComputePipelineStateWithFunction_error(&shader)
                .unwrap(), None, false, false, None);
        let heap = metal.create_heap_as(HeapKind::Resource, 16, true).unwrap();
        let (buffer, address) = metal.host_buffer(4096).unwrap();
        // SAFETY: the shared allocation is idle and the first word is mapped.
        unsafe { address.cast::<u32>().write(0) };
        metal.write_buffer(&heap, 0, &buffer, address, 4);
        let range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let dispatch = |resources| Dispatch {
            pipeline: &pipeline,
            root: RootArgs::from_bytes(91_u32.to_ne_bytes().to_vec()),
            resources,
            heaps: Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                ranges: &range,
                ranges_complete: false,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                has_root_buffers: true,
            },
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let unproved = [dispatch(vec![])];
        BASELINE.with(|baseline| baseline.set(true));
        assert!(
            publish(
                &metal,
                &PassSubmission {
                    passes: &[Pass::Compute(&unproved)],
                    waits: &[],
                    signals: &[]
                }
            )
            .is_err()
        );
        BASELINE.with(|baseline| baseline.set(false));
        let dispatches = [dispatch(vec![&buffer])];
        let passes = [Pass::Compute(&dispatches)];
        let work = PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[],
        };
        let (_, compared, differences) = publish(&metal, &work).expect("publish raw generation");
        assert!(compared > 0);
        assert_eq!(differences, 0);
        eprintln!("ready-packet check compared={compared} differences={differences}");

        let queue = metal.create_queue().unwrap();
        if mode() == Mode::Off {
            let (packet, _, _) = publish(&metal, &work).unwrap();
            assert!(
                encode_worker::enqueue(
                    &metal,
                    &queue,
                    packet,
                    encode_stats::commands(&work),
                    false
                )
                .is_ok_and(|result| result.is_ok())
            );
        } else {
            metal.submit_ready_passes(&queue, &work, false).unwrap();
        }
        assert_eq!(metal.command_buffers(), u64::from(mode() == Mode::Check));
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    passes: &[],
                    waits: &[],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5_000));
        // SAFETY: the same-queue signal follows the shader's write.
        assert_eq!(unsafe { address.cast::<u32>().read() }, 91);
    }
}

#[cfg(test)]
mod coverage_tests;
