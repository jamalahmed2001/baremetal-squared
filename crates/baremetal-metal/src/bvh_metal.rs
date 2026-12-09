//! Rebuild Metal primitive and instance acceleration structures from completed RDNA2 BVH
//! snapshots (#745, E3.1). Callers supply completed snapshots and keep guest data intact.
//! The node encoding matches baremetal-shader's emit/lower/bvh.rs.
//!
//! Live hook: [`BvhMetalCache`] / [`Metal::rebuild_bvh_snapshot`] behind `BAREMETAL_BVH_METAL_AS`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::time::Instant;

const NODE_UNIT: usize = 64;
// Version 6 layout from the rehydration and DXR work (434d4c3 and 932beb4 by Ahmet-Dedeler).
const VERSION: u32 = 6;
const BOTTOM_LEVEL: u32 = 0x8000_0000;
const PACKED_OR_UNSUPPORTED: u32 = 0x01fd_0000;
const POINTER_BITS: u32 = (1 << 29) - 1;
const MAX_NODES: usize = 65536;
const VERTICES: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
type CommandQueue = ProtocolObject<dyn MTLCommandQueue>;
type Device = ProtocolObject<dyn MTLDevice>;
type AccelerationStructure = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Build,
    Check,
}

fn mode(value: Option<&str>) -> Option<Mode> {
    match value {
        Some("1") => Some(Mode::Build),
        Some("check") => Some(Mode::Check),
        _ => None,
    }
}

struct Snapshot<'a> {
    bytes: &'a [u8],
    root: u32,
}

impl<'a> Snapshot<'a> {
    fn read(bytes: &'a [u8], bottom: bool) -> Result<Self, Fallback> {
        let header = bytes.get(..NODE_UNIT).ok_or(Fallback::OutOfBounds)?;
        let flags = word(header, 0);
        if flags & 0xffff != VERSION
            || (flags & BOTTOM_LEVEL != 0) != bottom
            || flags & PACKED_OR_UNSUPPORTED != 0
            || word(header, 44) != 0
        {
            return Err(Fallback::UnsupportedHeader);
        }
        let extent = (word(header, 4) as usize + 1) * NODE_UNIT;
        let bytes = bytes.get(..extent).ok_or(Fallback::OutOfBounds)?;
        Ok(Self {
            bytes,
            root: word(header, 48) & POINTER_BITS,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fallback {
    Disabled,
    UnsupportedDevice,
    UnsupportedNode,
    UnsupportedHeader,
    VisitedNode,
    OutOfBounds,
    InvalidGeometry,
    TooManyNodes,
    Empty,
    MissingBottomLevel,
    MetalBuildFailed,
}

#[derive(Default)]
struct Geometry {
    triangles: Vec<[[f32; 3]; 3]>,
    nodes: Vec<u32>,
}

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index..index + 4].try_into().unwrap())
}

fn walk(
    snapshot: Snapshot<'_>,
    mode: Mode,
    mut leaf: impl FnMut(u32, &[u8]) -> Result<(), Fallback>,
) -> Result<(), Fallback> {
    let mut visited = HashSet::new();
    let mut pending = vec![snapshot.root];
    while let Some(ptr) = pending.pop() {
        if visited.len() == MAX_NODES {
            return Err(Fallback::TooManyNodes);
        }
        if !visited.insert(ptr) {
            return Err(Fallback::VisitedNode);
        }
        let kind = (ptr & 7) as usize;
        let len = match kind {
            0..=4 => 64,
            5 | 6 => 128,
            _ => return Err(Fallback::UnsupportedNode),
        };
        let offset = (ptr & !7) as usize * 8;
        if offset < NODE_UNIT {
            return Err(Fallback::OutOfBounds);
        }
        let node = snapshot
            .bytes
            .get(offset..offset + len)
            .ok_or(Fallback::OutOfBounds)?;
        if !matches!(kind, 4 | 5) {
            leaf(ptr, node)?;
            continue;
        }
        for child in (0..4).rev() {
            let next = word(node, child * 4);
            // A sign bit marks an inactive child. Bits above the pointer belong to traversal.
            if next as i32 <= 0 {
                continue;
            }
            if mode == Mode::Check {
                check_box(kind, node, child)?;
            }
            pending.push(next & POINTER_BITS);
        }
    }
    Ok(())
}

fn decode(snapshot: Snapshot<'_>, mode: Mode) -> Result<Geometry, Fallback> {
    let mut out = Geometry::default();
    walk(snapshot, mode, |ptr, node| {
        let indices = VERTICES
            .get((ptr & 7) as usize)
            .ok_or(Fallback::UnsupportedNode)?;
        let tri =
            indices.map(|v| std::array::from_fn(|a| f32::from_bits(word(node, v * 12 + a * 4))));
        if !tri.iter().flatten().all(|v| v.is_finite()) {
            return Err(Fallback::InvalidGeometry);
        }
        out.triangles.push(tri);
        out.nodes.push(ptr);
        Ok(())
    })?;
    if out.triangles.is_empty() {
        return Err(Fallback::Empty);
    }
    Ok(out)
}

fn check_box(kind: usize, node: &[u8], child: usize) -> Result<(), Fallback> {
    for axis in 0..3 {
        let valid = if kind == 5 {
            let start = 16 + child * 24 + axis * 4;
            let lo = f32::from_bits(word(node, start));
            let hi = f32::from_bits(word(node, start + 12));
            lo.is_finite() && hi.is_finite() && lo <= hi
        } else {
            let start = 16 + child * 12;
            let half = |i: usize| {
                u16::from_le_bytes(node[start + i * 2..start + i * 2 + 2].try_into().unwrap())
            };
            let sort_key = |bits: u16| {
                if bits & 0x7fff == 0 {
                    0x8000
                } else if bits & 0x8000 != 0 {
                    !bits
                } else {
                    bits ^ 0x8000
                }
            };
            let (lo, hi) = (half(axis), half(axis + 3));
            [lo, hi].iter().all(|bits| bits & 0x7c00 != 0x7c00) && sort_key(lo) <= sort_key(hi)
        };
        if !valid {
            return Err(Fallback::InvalidGeometry);
        }
    }
    Ok(())
}

fn requested_mode() -> Result<Mode, Fallback> {
    if !baremetal_core::switch_on!(baremetal_core::switches::BVH_BUILDER) {
        return Err(Fallback::Disabled);
    }
    let value = baremetal_core::switches::BVH_METAL_AS.var_os();
    mode(value.as_deref().and_then(std::ffi::OsStr::to_str)).ok_or(Fallback::Disabled)
}

fn upload<T>(
    dev: &Device,
    records: &[T],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, Fallback> {
    // SAFETY: The records are nonempty contiguous C-layout values. Metal copies their bytes.
    unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::from(records).cast(),
            std::mem::size_of_val(records),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(Fallback::MetalBuildFailed)
}

fn finish(
    queue: &CommandQueue,
    dev: &Device,
    desc: &MTLAccelerationStructureDescriptor,
) -> Result<AccelerationStructure, Fallback> {
    let sizes = dev.accelerationStructureSizesWithDescriptor(desc);
    let structure = dev
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
        .ok_or(Fallback::MetalBuildFailed)?;
    let scratch = dev
        .newBufferWithLength_options(
            sizes.buildScratchBufferSize,
            MTLResourceOptions::StorageModePrivate,
        )
        .ok_or(Fallback::MetalBuildFailed)?;
    let cb = queue.commandBuffer().ok_or(Fallback::MetalBuildFailed)?;
    let encoder = cb
        .accelerationStructureCommandEncoder()
        .ok_or(Fallback::MetalBuildFailed)?;
    encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &structure, desc, &scratch, 0,
    );
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    (cb.status() == MTLCommandBufferStatus::Completed)
        .then_some(structure)
        .ok_or(Fallback::MetalBuildFailed)
}

pub struct MetalBvh {
    pub structure: AccelerationStructure,
    /// A guest node pointer for each Metal primitive ID.
    pub primitive_nodes: Vec<u32>,
    root: u32,
}

/// An opt-in builder on the queue's Metal device. Build outside the render lock.
pub struct BvhBuilder<'a> {
    queue: &'a CommandQueue,
    dev: Retained<Device>,
    mode: Mode,
}

impl<'a> BvhBuilder<'a> {
    pub fn new(queue: &'a CommandQueue) -> Result<Self, Fallback> {
        Self::with_mode(queue, requested_mode()?)
    }

    fn with_mode(queue: &'a CommandQueue, mode: Mode) -> Result<Self, Fallback> {
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            return Err(Fallback::UnsupportedDevice);
        }
        Ok(Self { queue, dev, mode })
    }

    /// Build from a completed BLAS snapshot starting at the guest descriptor base.
    pub fn build_bottom(&self, bytes: &[u8]) -> Result<MetalBvh, Fallback> {
        let snapshot = Snapshot::read(bytes, true)?;
        let root = snapshot.root;
        let geometry = decode(snapshot, self.mode)?;
        let buffer = upload(&self.dev, &geometry.triangles)?;
        let triangles = MTLAccelerationStructureTriangleGeometryDescriptor::new();
        triangles.setVertexBuffer(Some(&buffer));
        triangles.setVertexStride(std::mem::size_of::<[f32; 3]>());
        triangles.setTriangleCount(geometry.triangles.len());
        let desc = MTLPrimitiveAccelerationStructureDescriptor::new();
        let triangle_descriptor: &MTLAccelerationStructureGeometryDescriptor = &triangles;
        desc.setGeometryDescriptors(Some(&NSArray::from_slice(&[triangle_descriptor])));
        let structure = finish(self.queue, &self.dev, &desc)?;
        Ok(MetalBvh {
            structure,
            primitive_nodes: geometry.nodes,
            root,
        })
    }
    /// Build from a completed TLAS snapshot. Resolve guest BLAS addresses in the same
    /// completed generation. A missing or incompatible BLAS refuses the entire build.
    pub fn build_top<'b>(
        &self,
        bytes: &[u8],
        resolve: impl Fn(u64) -> Option<&'b MetalBvh>,
    ) -> Result<MetalTlas, Fallback> {
        let mut instances = Vec::new();
        let mut indices = HashMap::new();
        let mut children = Vec::new();
        walk(Snapshot::read(bytes, false)?, self.mode, |ptr, node| {
            if ptr & 7 != 6 {
                return Err(Fallback::UnsupportedNode);
            }
            let address = u64::from(word(node, 60)) << 8;
            let root = word(node, 56);
            let child = resolve(address).ok_or(Fallback::MissingBottomLevel)?;
            if child.root != root & POINTER_BITS
                || root & (1 << 30) != 0
                || !std::ptr::eq(&*child.structure.device(), &*self.dev)
            {
                return Err(Fallback::MissingBottomLevel);
            }
            let index = *indices.entry(address).or_insert_with(|| {
                let index = children.len() as u32;
                children.push(child.structure.clone());
                index
            });
            let record = instance_record(node, index)?;
            instances.push((word(node, 112), ptr, record));
            Ok(())
        })?;
        if instances.is_empty() {
            return Err(Fallback::Empty);
        }
        instances.sort_unstable_by_key(|i| i.0);
        if instances.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Fallback::InvalidGeometry);
        }
        let (instance_nodes, records): (Vec<_>, Vec<_>) = instances
            .into_iter()
            .map(|(_, node, record)| (node, record))
            .unzip();
        let buf = upload(&self.dev, &records)?;
        let desc = MTLInstanceAccelerationStructureDescriptor::new();
        desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
        desc.setInstanceDescriptorBuffer(Some(&buf));
        desc.setInstanceCount(records.len());
        desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&children)));
        let structure = finish(self.queue, &self.dev, &desc)?;
        Ok(MetalTlas {
            structure,
            instance_nodes,
            children,
        })
    }
}

/// An instance acceleration structure. Retain the BLAS resources for subsequent queries.
pub struct MetalTlas {
    pub structure: AccelerationStructure,
    pub instance_nodes: Vec<u32>,
    pub children: Vec<AccelerationStructure>,
}

/// Cached Metal acceleration structures keyed by guest VA + content hash (#745 E3.1).
#[derive(Default)]
pub struct BvhMetalCache {
    bottom: HashMap<(u64, u64), MetalBvh>,
    /// Guest VA → last content hash, so a new hash drops the stale entry.
    bottom_generation: HashMap<u64, u64>,
    top: HashMap<(u64, u64), MetalTlas>,
    top_generation: HashMap<u64, u64>,
    built: u64,
    cached: u64,
    fallback_reason: Option<Fallback>,
    fallback_counts: HashMap<Fallback, u64>,
    last_summary: Option<Instant>,
}

impl BvhMetalCache {
    pub fn built(&self) -> u64 {
        self.built
    }

    pub fn cached(&self) -> u64 {
        self.cached
    }

    pub fn fallback_reason(&self) -> Option<Fallback> {
        self.fallback_reason
    }

    fn note_fallback(&mut self, reason: Fallback) {
        self.fallback_reason = Some(reason);
        *self.fallback_counts.entry(reason).or_default() += 1;
    }

    /// Rebuild or reuse a bottom-level structure. No-op cost when the switch is off.
    pub fn rebuild_bottom<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
    ) -> Result<&'a MetalBvh, Fallback> {
        let mode = match requested_mode() {
            Ok(mode) => mode,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        self.rebuild_bottom_with_mode(queue, guest_va, content_hash, bytes, mode)
    }

    fn rebuild_bottom_with_mode<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
        mode: Mode,
    ) -> Result<&'a MetalBvh, Fallback> {
        let key = (guest_va, content_hash);
        if self.bottom.contains_key(&key) {
            self.cached += 1;
            self.maybe_log(mode);
            return Ok(self.bottom.get(&key).expect("contains"));
        }
        if let Some(old) = self.bottom_generation.insert(guest_va, content_hash)
            && old != content_hash
        {
            self.bottom.remove(&(guest_va, old));
        }
        let builder = match BvhBuilder::with_mode(queue, mode) {
            Ok(builder) => builder,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        let bvh = match builder.build_bottom(bytes) {
            Ok(bvh) => bvh,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        self.built += 1;
        self.bottom.insert(key, bvh);
        self.maybe_log(mode);
        Ok(self.bottom.get(&key).expect("just inserted"))
    }

    /// Rebuild or reuse a top-level structure. Resolves BLAS entries from this cache by guest VA.
    pub fn rebuild_top<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
        blas_hash: impl Fn(u64) -> Option<u64>,
    ) -> Result<&'a MetalTlas, Fallback> {
        let mode = match requested_mode() {
            Ok(mode) => mode,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        self.rebuild_top_with_mode(queue, guest_va, content_hash, bytes, mode, blas_hash)
    }

    fn rebuild_top_with_mode<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
        mode: Mode,
        blas_hash: impl Fn(u64) -> Option<u64>,
    ) -> Result<&'a MetalTlas, Fallback> {
        let key = (guest_va, content_hash);
        if self.top.contains_key(&key) {
            self.cached += 1;
            self.maybe_log(mode);
            return Ok(self.top.get(&key).expect("contains"));
        }
        if let Some(old) = self.top_generation.insert(guest_va, content_hash)
            && old != content_hash
        {
            self.top.remove(&(guest_va, old));
        }
        let builder = match BvhBuilder::with_mode(queue, mode) {
            Ok(builder) => builder,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        // Collect BLAS keys first so the resolve closure can look them up without borrowing self
        // across the build (the map may not grow during resolve).
        let bottoms = &self.bottom;
        let tlas = match builder.build_top(bytes, |address| {
            let hash = blas_hash(address)?;
            bottoms.get(&(address, hash))
        }) {
            Ok(tlas) => tlas,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        self.built += 1;
        self.top.insert(key, tlas);
        self.maybe_log(mode);
        Ok(self.top.get(&key).expect("just inserted"))
    }

    fn maybe_log(&mut self, mode: Mode) {
        let now = Instant::now();
        if self
            .last_summary
            .is_some_and(|t| now.duration_since(t) < std::time::Duration::from_secs(1))
        {
            return;
        }
        self.last_summary = Some(now);
        let check = mode == Mode::Check;
        tracing::info!(
            built = self.built,
            cached = self.cached,
            bottoms = self.bottom.len(),
            tops = self.top.len(),
            fallback = ?self.fallback_reason,
            check,
            "bvh_metal: acceleration structure cache"
        );
    }

    /// Force a diagnostic summary line (tests / check mode).
    pub fn log_summary(&mut self, check: bool) {
        tracing::info!(
            built = self.built,
            cached = self.cached,
            bottoms = self.bottom.len(),
            tops = self.top.len(),
            fallback = ?self.fallback_reason,
            fallbacks = ?self.fallback_counts,
            check,
            "bvh_metal: acceleration structure cache"
        );
    }
}

/// Whether the live Metal AS rebuild hook is armed (`BAREMETAL_BVH_BUILDER` + `BAREMETAL_BVH_METAL_AS`).
pub fn live_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested_mode().is_ok())
}

impl crate::metal::Metal {
    /// Opt-in rebuild of a completed BLAS snapshot into a cached Metal acceleration structure.
    /// Returns [`Fallback::Disabled`] immediately when the switches are off.
    pub fn rebuild_bvh_snapshot(
        &self,
        queue: &crate::metal::Queue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
    ) -> Result<AccelerationStructure, Fallback> {
        if !live_enabled() {
            return Err(Fallback::Disabled);
        }
        self.bvh_metal
            .borrow_mut()
            .rebuild_bottom(&queue.0, guest_va, content_hash, bytes)
            .map(|bvh| bvh.structure.clone())
    }

    /// Opt-in TLAS rebuild. `blas_hash` maps a guest BLAS VA to the content hash used when that
    /// BLAS was cached via [`Self::rebuild_bvh_snapshot`].
    pub fn rebuild_bvh_top_snapshot(
        &self,
        queue: &crate::metal::Queue,
        guest_va: u64,
        content_hash: u64,
        bytes: &[u8],
        blas_hash: impl Fn(u64) -> Option<u64>,
    ) -> Result<AccelerationStructure, Fallback> {
        if !live_enabled() {
            return Err(Fallback::Disabled);
        }
        self.bvh_metal
            .borrow_mut()
            .rebuild_top(&queue.0, guest_va, content_hash, bytes, blas_hash)
            .map(|tlas| tlas.structure.clone())
    }
}

fn instance_record(
    node: &[u8],
    acceleration_index: u32,
) -> Result<MTLAccelerationStructureUserIDInstanceDescriptor, Fallback> {
    let transform: [f32; 12] = std::array::from_fn(|i| f32::from_bits(word(node, i * 4)));
    if !transform.iter().all(|v| v.is_finite()) {
        return Err(Fallback::InvalidGeometry);
    }
    let id_mask = word(node, 48);
    let offset_flags = word(node, 52);
    let options = MTLAccelerationStructureInstanceOptions::from_bits(offset_flags >> 24)
        .ok_or(Fallback::UnsupportedNode)?;
    if options.contains(
        MTLAccelerationStructureInstanceOptions::Opaque
            | MTLAccelerationStructureInstanceOptions::NonOpaque,
    ) {
        return Err(Fallback::InvalidGeometry);
    }
    Ok(MTLAccelerationStructureUserIDInstanceDescriptor {
        transformationMatrix: MTLPackedFloat4x3 {
            columns: std::array::from_fn(|i| MTLPackedFloat3 {
                x: transform[i],
                y: transform[4 + i],
                z: transform[8 + i],
            }),
        },
        options,
        mask: id_mask >> 24,
        intersectionFunctionTableOffset: offset_flags & 0x00ff_ffff,
        accelerationStructureIndex: acceleration_index,
        userID: id_mask & 0x00ff_ffff,
    })
}

#[cfg(test)]
#[path = "bvh_metal_tests.rs"]
mod tests;
