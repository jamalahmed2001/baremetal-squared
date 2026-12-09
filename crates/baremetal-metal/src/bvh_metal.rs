//! Rebuild Metal primitive and instance acceleration structures from completed RDNA2 BVH
//! snapshots (#745, E3.1). Callers supply completed snapshots and keep guest data intact.
//! Node decode lives in [`crate::bvh_decode`].
//!
//! Live hook: [`BvhMetalCache`] / [`Metal::rebuild_bvh_snapshot`] behind `BAREMETAL_BVH_METAL_AS`.

use crate::bvh_decode::{self, Instance, Mode, POINTER_BITS, Snapshot};
pub use crate::bvh_decode::Fallback;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::time::Instant;

type CommandQueue = ProtocolObject<dyn MTLCommandQueue>;
type Device = ProtocolObject<dyn MTLDevice>;
type AccelerationStructure = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

fn mode(value: Option<&str>) -> Option<Mode> {
    match value {
        Some("1") => Some(Mode::Build),
        Some("check") => Some(Mode::Check),
        _ => None,
    }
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
    /// Axis-aligned bounds of the decoded triangles (min, max).
    pub bounds: ([f32; 3], [f32; 3]),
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
        let geometry = bvh_decode::decode_bottom(snapshot, self.mode)?;
        let bounds = bvh_decode::geometry_bounds(&geometry).ok_or(Fallback::Empty)?;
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
            bounds,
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
        let instances = bvh_decode::decode_top(Snapshot::read(bytes, false)?, self.mode)?;
        let mut indices = HashMap::new();
        let mut children = Vec::new();
        let mut records = Vec::with_capacity(instances.len());
        let mut instance_nodes = Vec::with_capacity(instances.len());
        for inst in &instances {
            let child = resolve(inst.blas_address).ok_or(Fallback::MissingBottomLevel)?;
            if child.root != inst.blas_root & POINTER_BITS
                || inst.blas_root & (1 << 30) != 0
                || !std::ptr::eq(&*child.structure.device(), &*self.dev)
            {
                return Err(Fallback::MissingBottomLevel);
            }
            let index = *indices.entry(inst.blas_address).or_insert_with(|| {
                let index = children.len() as u32;
                children.push(child.structure.clone());
                index
            });
            records.push(instance_record(inst, index)?);
            instance_nodes.push(inst.ptr);
        }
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
    /// Most recently inserted TLAS key (for `BAREMETAL_HW_RT` encoder bind).
    latest_top: Option<(u64, u64)>,
    /// Zero-instance TLAS so Metal never sees a null `gpuResourceID` before the first rebuild.
    empty_top: Option<MetalTlas>,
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
        self.latest_top = Some(key);
        self.maybe_log(mode);
        Ok(self.top.get(&key).expect("just inserted"))
    }

    /// Latest built TLAS, or a once-built empty 0-instance TLAS (never a null resource ID).
    pub fn tlas_for_bind<'a>(
        &'a mut self,
        queue: &CommandQueue,
    ) -> Result<&'a MetalTlas, Fallback> {
        if let Some(key) = self.latest_top
            && self.top.contains_key(&key)
        {
            return Ok(self.top.get(&key).expect("contains"));
        }
        if self.empty_top.is_none() {
            self.empty_top = Some(empty_tlas(queue)?);
        }
        Ok(self.empty_top.as_ref().expect("just set"))
    }

    /// Test/helper: remember a built TLAS as the latest bind target.
    pub fn set_latest_tlas(&mut self, guest_va: u64, content_hash: u64, tlas: MetalTlas) {
        let key = (guest_va, content_hash);
        self.top.insert(key, tlas);
        self.latest_top = Some(key);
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
    /// TLAS (or empty fallback) for `BAREMETAL_HW_RT` encoder bind: structure + resident BLASes.
    pub(crate) fn hw_rt_tlas_bind(
        &self,
    ) -> Option<(AccelerationStructure, Vec<AccelerationStructure>)> {
        let mut cache = self.bvh_metal.borrow_mut();
        if let Some(key) = cache.latest_top
            && let Some(tlas) = cache.top.get(&key)
        {
            return Some((tlas.structure.clone(), tlas.children.clone()));
        }
        if cache.empty_top.is_none() {
            let queue = self.dev.newCommandQueue()?;
            match empty_tlas(&queue) {
                Ok(tlas) => cache.empty_top = Some(tlas),
                Err(_) => return None,
            }
        }
        let tlas = cache.empty_top.as_ref()?;
        Some((tlas.structure.clone(), tlas.children.clone()))
    }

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

fn empty_tlas(queue: &CommandQueue) -> Result<MetalTlas, Fallback> {
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return Err(Fallback::UnsupportedDevice);
    }
    let desc = MTLInstanceAccelerationStructureDescriptor::new();
    desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
    desc.setInstanceCount(0);
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_slice(
        &[] as &[&ProtocolObject<dyn MTLAccelerationStructure>],
    )));
    let structure = finish(queue, &dev, &desc)?;
    Ok(MetalTlas {
        structure,
        instance_nodes: Vec::new(),
        children: Vec::new(),
    })
}

fn instance_record(
    inst: &Instance,
    acceleration_index: u32,
) -> Result<MTLAccelerationStructureUserIDInstanceDescriptor, Fallback> {
    let options = MTLAccelerationStructureInstanceOptions::from_bits(inst.offset_flags >> 24)
        .ok_or(Fallback::UnsupportedNode)?;
    if options.contains(
        MTLAccelerationStructureInstanceOptions::Opaque
            | MTLAccelerationStructureInstanceOptions::NonOpaque,
    ) {
        return Err(Fallback::InvalidGeometry);
    }
    let transform = &inst.transform;
    Ok(MTLAccelerationStructureUserIDInstanceDescriptor {
        // Xbox / D3D12 stores row-major 3×4; Metal's packed 4×3 is column-major of that.
        transformationMatrix: MTLPackedFloat4x3 {
            columns: std::array::from_fn(|i| MTLPackedFloat3 {
                x: transform[i],
                y: transform[4 + i],
                z: transform[8 + i],
            }),
        },
        options,
        mask: inst.id_mask >> 24,
        intersectionFunctionTableOffset: inst.offset_flags & 0x00ff_ffff,
        accelerationStructureIndex: acceleration_index,
        userID: inst.id_mask & 0x00ff_ffff,
    })
}

/// `MTLResourceID` is a transparent u64 whose field is crate-private in `objc2-metal`.
#[cfg(test)]
fn resource_id(id: MTLResourceID) -> u64 {
    // SAFETY: MTLResourceID is one u64 (`Encode`d as such).
    unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
}

#[cfg(test)]
#[path = "bvh_metal_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hw_rt_tests.rs"]
mod hw_rt_tests;
