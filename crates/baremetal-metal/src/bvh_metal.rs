//! RDNA2 BVH snapshots and Stage-4 live Xbox BLAS/TLAS → Metal AS (`BvhMetalCache`).

use crate::bvh_decode::{self, Instance, Mode, POINTER_BITS, Snapshot};
pub use crate::bvh_decode::Fallback;
use crate::rt_gpu_sanitize::{self as sanitize, Mode as SanitizeMode};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use baremetal_core::fast_hash::{FxHashMap as HashMap, FxHashSet as HashSet, FxHasher};
use std::cell::Cell;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Cap live BLASes so a long session cannot unbounded-grow AS memory on 36 GB hosts.
/// Compact aliases share `Rc<MetalBvh>` while occupying map entries, and world streaming crosses
/// 8,192 live entries late in a run (`missed_blas` thrashing); 16,384 (~3.2 MiB host metadata,
/// compacted exact-sized static ASes) covers the full working set with `BAREMETAL_MAX_LIVE_BLAS`
/// override for tuning.
const MAX_LIVE_BLAS_DEFAULT: usize = 32768;
const MAX_LIVE_BLAS_MIN: usize = 1024;
const MAX_LIVE_BLAS_MAX: usize = 65536;

fn parse_max_live_blas(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(MAX_LIVE_BLAS_DEFAULT, |n| {
            n.clamp(MAX_LIVE_BLAS_MIN, MAX_LIVE_BLAS_MAX)
        })
}

fn max_live_blas() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        parse_max_live_blas(std::env::var("BAREMETAL_MAX_LIVE_BLAS").ok().as_deref())
    })
}

/// Cap cached CPU-decoded Xbox geometry upload buffers with LRU partial eviction + byte budgets
/// so large outdoor scenes (>1,024 active M53 meshlets) never thrash and wipe the whole cache
/// while bounding unified-memory footprint.
const MAX_DECODED_UPLOADS: usize = 4096;
const MAX_DECODED_UPLOAD_BYTES: usize = 128 * 1024 * 1024;
const MAX_DECODED_INDEX_UPLOADS: usize = 8192;
const MAX_DECODED_INDEX_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound for the reusable private AS build scratch buffer (grows on demand up to this).
const MAX_SCRATCH_BYTES: usize = 256 * 1024 * 1024;

/// Metal AS scratch offset alignment (device requirement for build/refit scratch ranges).
const SCRATCH_ALIGN: usize = 256;
/// Cap on summed per-job scratch ranges within one pending CB (`BAREMETAL_METAL_RT_SCRATCH_PER_JOB`).
const SCRATCH_PER_JOB_CAP: usize = 64 * 1024 * 1024;

/// In-flight frames that may still read a prior TLAS / instance buffer (8-deep ring).
const TLAS_RING: usize = 8;
/// Dedicated RT `MTLResidencySet` ring depth (matches `VRT1_HEADER_RING = 16` so pipelined frames
/// with multiple TLASes never evict live BLAS/TLAS residency under in-flight RayQuery CBs).
const RT_RESIDENCY_RING: usize = 16;

/// 8-deep sanitize ring so async `flush_pending_builds()` never overwrites in-flight GPU buffers.
const SANITIZE_RING: usize = 8;
/// Per-ring VF6 record slots (`4 × 512 × 32 B = 64 KiB` shared buffer).
const SANITIZE_RECORDS_PER_RING: usize = 512;

/// Instance-descriptor MTLBuffer growth quantum (absorbs 1796↔1804 instance jitter).
const TLAS_BUF_QUANTUM: usize = 256 * 1024;
/// TLAS `MTLAccelerationStructure` growth quantum (only ~5 live TLASes).
const AS_SIZE_QUANTUM: usize = 1024 * 1024;
/// Refittable BLAS growth quantum (16 KiB; static BLASes allocate exact `need` — quantizing
/// 6,250 static BLASes to 1 MiB wasted ~6.25 GiB of unified RAM!).
const BLAS_REFIT_QUANTUM: usize = 16 * 1024;
/// Scratch buffer growth quantum (shared across batched builds).
const SCRATCH_QUANTUM: usize = 1024 * 1024;
/// Metal `MTLAttributeFormatFloat3`.
const MTL_FLOAT3: u32 = 30;

type ComputePipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Lazily compiled VF6 sanitize kernels + 4-deep ringed scratch outputs & per-job records.
struct SanitizePass {
    scan: ComputePipeline,
    write: ComputePipeline,
    records: SharedBuffer,
    /// 4-deep ringed pooled output buffers (vertex/index), grown by [`sanitize::OUT_QUANTUM`].
    out_pools: [Vec<SharedBuffer>; SANITIZE_RING],
    out_cursors: [usize; SANITIZE_RING],
    ring: usize,
    record_cursor: usize,
}

impl SanitizePass {
    fn try_new(dev: &Device) -> Option<Self> {
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(sanitize::MSL), None)
            .ok()?;
        let scan_fn = lib.newFunctionWithName(&NSString::from_str(sanitize::SCAN_FUNCTION))?;
        let write_fn = lib.newFunctionWithName(&NSString::from_str(sanitize::WRITE_FUNCTION))?;
        let scan = dev.newComputePipelineStateWithFunction_error(&scan_fn).ok()?;
        let write = dev.newComputePipelineStateWithFunction_error(&write_fn).ok()?;
        let records = dev.newBufferWithLength_options(
            SANITIZE_RING * SANITIZE_RECORDS_PER_RING * sanitize::RECORD_BYTES as usize,
            MTLResourceOptions::StorageModeShared,
        )?;
        Some(Self {
            scan,
            write,
            records,
            out_pools: std::array::from_fn(|_| Vec::new()),
            out_cursors: [0; SANITIZE_RING],
            ring: 0,
            record_cursor: 0,
        })
    }

    /// Advance to the next ring partition after `cb.commit()` so in-flight GPU work
    /// never races with the next batch's `vf6_scan` / `vf6_write` outputs or records.
    fn advance_ring(&mut self) {
        self.ring = (self.ring + 1) % SANITIZE_RING;
        self.out_cursors[self.ring] = 0;
        self.record_cursor = 0;
    }

    /// Allocate & initialize a fresh 32-byte VF6 record slot in the active ring partition.
    fn take_record_offset(&mut self, dev: &Device) -> Result<(SharedBuffer, u64), Fallback> {
        let init = sanitize::record_init();
        if self.record_cursor < SANITIZE_RECORDS_PER_RING {
            let slot = self.ring * SANITIZE_RECORDS_PER_RING + self.record_cursor;
            self.record_cursor += 1;
            let byte_off = (slot * sanitize::RECORD_BYTES as usize) as u64;
            // SAFETY: active ring partition is disjoint from in-flight CBs; slot is exclusive to this job.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    init.as_ptr(),
                    self.records
                        .contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(byte_off as usize),
                    sanitize::RECORD_BYTES as usize,
                );
            }
            return Ok((self.records.clone(), byte_off));
        }
        // Overflow past 512 geometries in one CB: allocate a fresh single-use record buffer.
        let buf = dev
            .newBufferWithLength_options(
                sanitize::RECORD_BYTES as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(Fallback::MetalBuildFailed)?;
        // SAFETY: brand new buffer, exclusive CPU init before encode.
        unsafe {
            std::ptr::copy_nonoverlapping(
                init.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                sanitize::RECORD_BYTES as usize,
            );
        }
        Ok((buf, 0))
    }

    fn take_out(&mut self, dev: &Device, need: usize) -> Result<SharedBuffer, Fallback> {
        let need = sanitize::quantize_out(need);
        let pool = &mut self.out_pools[self.ring];
        let cursor = &mut self.out_cursors[self.ring];
        if let Some(best) = (*cursor..pool.len())
            .filter(|&i| pool[i].length() >= need)
            .min_by_key(|&i| pool[i].length())
        {
            pool.swap(*cursor, best);
            let buf = pool[*cursor].clone();
            *cursor += 1;
            return Ok(buf);
        }
        let buf = dev
            .newBufferWithLength_options(need, MTLResourceOptions::StorageModeShared)
            .ok_or(Fallback::MetalBuildFailed)?;
        pool.push(buf.clone());
        let last = pool.len() - 1;
        pool.swap(*cursor, last);
        *cursor += 1;
        Ok(buf)
    }
}

/// Round `need` up to a multiple of `quantum` (at least `quantum`).
fn quantize_cap(need: usize, quantum: usize) -> usize {
    let need = need.max(1);
    let q = quantum.max(1);
    need.div_ceil(q).saturating_mul(q)
}

/// `IRRaytracingAccelerationStructureGPUHeader` (metal_irconverter_runtime.h / MetalX C4).
pub(crate) const IR_AS_HEADER_BYTES: usize = 64;
/// Zeroed `contribution[]` room after the header (covers the live 2,304-instance world TLAS).
const IR_AS_CONTRIB_ENTRIES: usize = 8192;
const IR_AS_BUFFER_BYTES: usize = IR_AS_HEADER_BYTES + IR_AS_CONTRIB_ENTRIES * 4;

/// MetalX C4 / VRT1: live top-level slots `1..=TOP_SLOTS`; slot `0` is the empty TLAS.
pub const TOP_SLOTS: usize = 8;
/// Slot 0 (empty) + live slots 1..=8 → nine `IRRaytracingAccelerationStructureGPUHeader`s.
/// Nine-slot VRT1 header table (slot 0 = empty TLAS, slots 1..=8 = live TLASes),
/// rotated across a 4-deep ring so CPU updates never overwrite an in-flight GPU frame's headers.
pub const VRT1_HEADER_COUNT: usize = TOP_SLOTS + 1;
pub const VRT1_HEADER_RING: usize = 16;
pub const VRT1_RESERVED_SLOTS: usize = VRT1_HEADER_COUNT * VRT1_HEADER_RING;
const VRT1_HEADERS_BYTES: usize = VRT1_RESERVED_SLOTS * IR_AS_HEADER_BYTES;
/// Shared zeroed `contribution[]` tail after the VRT1 header ring so
/// `IRRaytracingAccelerationStructureGPUHeader::addressOfInstanceContributions` is never null.
const VRT1_BUFFER_BYTES: usize = VRT1_HEADERS_BYTES + IR_AS_CONTRIB_ENTRIES * 4;

type CommandQueue = ProtocolObject<dyn MTLCommandQueue>;
type Device = ProtocolObject<dyn MTLDevice>;
type AccelerationStructure = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
/// Shared MTLBuffer retained for Xbox-decoded geometry uploads (visible to baremetal-gpu feed).
pub type HwRtMetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type SharedBuffer = HwRtMetalBuffer;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type AccelEncoder = Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>;
type ComputeEncoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// Queued BLAS build/refit/size-query deferred while a sanitize compute encoder stays open (batch Compute→BLAS).
enum PendingBlasOp {
    Build {
        structure: AccelerationStructure,
        desc: Retained<MTLAccelerationStructureDescriptor>,
        scratch_len: usize,
    },
    Refit {
        source: AccelerationStructure,
        dest: AccelerationStructure,
        desc: Retained<MTLAccelerationStructureDescriptor>,
        scratch_len: usize,
    },
    WriteCompactedSize {
        structure: AccelerationStructure,
        buf: SharedBuffer,
        offset: usize,
    },
}

/// Pack MetalX's `IRRaytracingAccelerationStructureGPUHeader`.
pub(crate) fn ir_as_slot_header(resource_id: u64, contributions_va: u64) -> [u8; IR_AS_HEADER_BYTES] {
    let mut h = [0u8; IR_AS_HEADER_BYTES];
    h[0..8].copy_from_slice(&resource_id.to_le_bytes());
    h[8..16].copy_from_slice(&contributions_va.to_le_bytes());
    h
}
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

fn upload_bytes(
    dev: &Device,
    bytes: &[u8],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, Fallback> {
    if bytes.is_empty() {
        return Err(Fallback::Empty);
    }
    // SAFETY: nonempty byte slice; Metal copies.
    unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::from(bytes).cast(),
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(Fallback::MetalBuildFailed)
}

/// Synchronous one-shot build (standalone [`BvhBuilder`] / unit tests). Allocates a fresh scratch.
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
            sizes.buildScratchBufferSize.max(1),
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
    /// Built with `MTLAccelerationStructureUsage::Refit` (ALLOW_UPDATE / skinned updates).
    refittable: bool,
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
            refittable: false,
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
        let mut indices = HashMap::default();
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

/// Cadence (in frames) for trimming idle `blas_refit_pool` historical ring slots.
const REFIT_TRIM_CADENCE: u64 = 64;
/// Idle window (in frames since last refit) before releasing a ring's 3 inactive historical slots.
const REFIT_IDLE_FRAMES: u64 = 120;

/// 4-deep ring of reusable refit-destination BLASes for one dynamic guest VA so
/// `build_queue` refits never mutate a BLAS still read by an in-flight RTGI frame.
#[derive(Default)]
struct BlasRefitRing {
    structures: [Option<AccelerationStructure>; TLAS_RING],
    i: usize,
    /// Cached Metal AS sizes for this VA: `(layout_hash, as_size, refit_scratch, build_scratch)`.
    sizes_cache: Option<(u64, usize, usize, usize)>,
    /// Monotonic `BvhMetalCache::frame_tick` of the most recent refit on this VA.
    last_refit_frame: u64,
    /// Consecutive `refit()` operations since the last full BLAS build (`0` after any full build).
    refit_count: u32,
    /// Exact `MTLAccelerationStructureUsage` flags used to build the current live BLAS in this ring.
    last_usage: Option<MTLAccelerationStructureUsage>,
}

impl BlasRefitRing {
    fn next_slot(&mut self) -> usize {
        let slot = self.i % TLAS_RING;
        self.i = self.i.wrapping_add(1);
        slot
    }
}

/// Triple-buffered TLAS AS + instance-descriptor MTLBuffer for one guest VA.
#[derive(Default)]
struct TlasRing {
    structures: [Option<AccelerationStructure>; TLAS_RING],
    instance_bufs: [Option<SharedBuffer>; TLAS_RING],
    as_sizes: [usize; TLAS_RING],
    buf_sizes: [usize; TLAS_RING],
    i: usize,
    /// Consecutive TLAS `refit()` operations since the last full rebuild (`0` after a full build).
    refit_count: u32,
    /// Instance count of `last_refittable` (must match exactly to refit).
    last_instance_count: usize,
    /// Child BLAS VA + size + instance-index topology hash of `last_refittable`.
    last_topology_hash: u64,
    /// Most recent TLAS for this guest VA if it was built/refit with `MTLAccelerationStructureUsage::Refit`.
    last_refittable: Option<AccelerationStructure>,
}

impl TlasRing {
    fn next_slot(&mut self) -> usize {
        let slot = self.i % TLAS_RING;
        self.i = self.i.wrapping_add(1);
        slot
    }
}

/// One triangle geometry already resolved to a Metal buffer + byte offset.
pub struct LiveTriangleGeom<'a> {
    pub vertex: &'a ProtocolObject<dyn MTLBuffer>,
    pub vertex_offset: usize,
    pub vertex_stride: usize,
    pub vertex_count: u32,
    /// `MTLAttributeFormat` raw value (e.g. Float3 = 30).
    pub vertex_format: u32,
    pub index: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
    /// 2 = UInt16, 4 = UInt32.
    pub index_stride: u32,
    pub index_count: u32,
    /// Optional 48-byte row-major 3x4 `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC::Transform3x4`.
    pub transform: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
    pub opaque: bool,
}

/// One D3D12 instance desc for a live TLAS build.
#[derive(Clone, Copy, Debug)]
pub struct LiveInstance {
    /// Row-major 3×4 affine matrix. Translation is `(transform[0][3], transform[1][3], transform[2][3])`.
    pub transform: [[f32; 4]; 3],
    pub instance_id: u32,
    pub mask: u8,
    pub contribution: u32,
    pub flags: u8,
    pub blas_va: u64,
}

/// Minimum static BLAS size (bytes) worth querying for two-phase async compaction (srt54558 #153).
const BLAS_COMPACT_MIN_BYTES: usize = 4096;
/// Minimum byte savings required to perform a GPU `copyAndCompactAccelerationStructure`.
const BLAS_COMPACT_MIN_SAVINGS: usize = 2048;
/// Default byte cap per frame drain so world-load bursts compact smoothly without frame-time hitches.
const BLAS_COMPACT_BUDGET_PER_DRAIN_DEFAULT: usize = 4 * 1024 * 1024;
/// Default max static BLASes compacted per drain (avoids multi-thousand AS alloc + copy spikes).
const BLAS_COMPACT_MAX_COUNT_PER_DRAIN_DEFAULT: usize = 32;
/// Number of 4-byte `u32` compacted-size query slots per shared buffer batch.
const BLAS_COMPACT_SLOTS_PER_BUF: usize = 2048;
/// Drain ready static-BLAS compact copies every N TLAS content-hash misses (transform hashes miss every frame).
const BLAS_COMPACT_DRAIN_CADENCE_DEFAULT: u64 = 4;

fn parse_blas_compact_budget_bytes(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .map_or(BLAS_COMPACT_BUDGET_PER_DRAIN_DEFAULT, |mb| {
            mb.clamp(1, 256).saturating_mul(1024 * 1024)
        })
}

fn blas_compact_budget_per_drain() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        parse_blas_compact_budget_bytes(
            std::env::var("BAREMETAL_METAL_BLAS_COMPACT_BUDGET_MB")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_blas_compact_max_count(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map_or(BLAS_COMPACT_MAX_COUNT_PER_DRAIN_DEFAULT, |n| {
            n.clamp(1, 4096)
        })
}

fn blas_compact_max_count_per_drain() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| {
        parse_blas_compact_max_count(
            std::env::var("BAREMETAL_METAL_BLAS_COMPACT_MAX_PER_DRAIN")
                .ok()
                .as_deref(),
        )
    })
}

/// True when the per-drain static BLAS compaction throttle (count or byte budget) is reached.
/// Always allows at least 1 entry even if a single giant BLAS exceeds `max_bytes`.
#[inline]
pub(crate) fn should_stop_compact_drain(
    compacted_count: usize,
    budget_used: usize,
    next_size: usize,
    max_count: usize,
    max_bytes: usize,
) -> bool {
    if compacted_count >= max_count {
        return true;
    }
    budget_used > 0 && budget_used.saturating_add(next_size) > max_bytes
}

/// `BAREMETAL_METAL_BLAS_COMPACT`: two-phase async static BLAS compaction (default ON; `0` off).
pub fn blas_compact_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL_BLAS_COMPACT").as_deref() != Ok("0"))
}

/// `BAREMETAL_METAL_BLAS_COMPACT_DRAIN`: `1` = every miss; unset = 4; `0` = only new guest TLAS VA.
fn blas_compact_drain_cadence() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("BAREMETAL_METAL_BLAS_COMPACT_DRAIN").as_deref() {
        Ok(s) => s.parse().unwrap_or(BLAS_COMPACT_DRAIN_CADENCE_DEFAULT),
        Err(_) => BLAS_COMPACT_DRAIN_CADENCE_DEFAULT,
    })
}

/// New TLAS VA always drains; else every `cadence` misses (`0` → never on rebuild).
pub(crate) fn should_drain_compactions_on_tlas_miss(
    is_new_tlas_va: bool,
    miss_count: u64,
    cadence: u64,
) -> bool {
    if is_new_tlas_va {
        return true;
    }
    cadence != 0 && miss_count % cadence == 0
}

/// `BAREMETAL_METAL_RT_SCRATCH_PER_JOB=1`: disjoint per-job scratch ranges (default OFF).
fn rt_scratch_per_job_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL_RT_SCRATCH_PER_JOB").as_deref() == Ok("1"))
}

/// `BAREMETAL_METAL_RT_TLAS_DEDUP=0`: disable unchanged-instance TLAS GPU-build skip (default ON).
/// Skips only when Metal instance-descriptor bytes + child AS resource ids + BLAS generations
/// match the live TLAS for that guest VA (bit-identical acceleration structure).
fn tlas_input_dedup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL_RT_TLAS_DEDUP").as_deref() != Ok("0"))
}

/// `BAREMETAL_ASYNC_RT_QUEUE=1`: early-commit AS batches on `build_queue` for raster overlap.
pub fn async_rt_queue_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_ASYNC_RT_QUEUE").as_deref() == Ok("1"))
}

/// Write-generation of one BLAS geometry dependency (vertices, indices, or transforms).
///
/// `Unknown` fails closed: unchanged PERFORM_UPDATE reuse is forbidden. Title / GPU-written /
/// aliased ranges that lack a tracked generation must use [`BlasDepWriteGen::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlasDepWriteGen {
    /// No buffer for this dependency (e.g. non-indexed geometry, no Transform3x4).
    Absent,
    /// Proven generation (decoded immutable upload, or host-tracked CPU write gen).
    Known(u64),
    /// Present but untracked — remap, alias, GPU write, or missing tracker.
    #[default]
    Unknown,
}

/// Per-geometry write generations for the three BLAS inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BlasGeomWriteGens {
    pub vertex: BlasDepWriteGen,
    pub index: BlasDepWriteGen,
    pub transform: BlasDepWriteGen,
}

/// Stable generation stamped on CPU-decoded immutable uploads (never rewritten in place).
pub const DECODED_IMMUTABLE_WRITE_GEN: u64 = 1;

/// Fail-closed write-gen compare: any `Unknown`, length mismatch, or Absent↔Known flip refuses reuse.
#[inline]
pub fn blas_write_gens_allow_unchanged_reuse(
    previous: &[BlasGeomWriteGens],
    next: &[BlasGeomWriteGens],
) -> bool {
    if previous.len() != next.len() || next.is_empty() {
        return false;
    }
    previous.iter().zip(next.iter()).all(|(p, n)| {
        dep_write_gen_unchanged(p.vertex, n.vertex)
            && dep_write_gen_unchanged(p.index, n.index)
            && dep_write_gen_unchanged(p.transform, n.transform)
    })
}

#[inline]
fn dep_write_gen_unchanged(prev: BlasDepWriteGen, next: BlasDepWriteGen) -> bool {
    match (prev, next) {
        (_, BlasDepWriteGen::Unknown) | (BlasDepWriteGen::Unknown, _) => false,
        (BlasDepWriteGen::Absent, BlasDepWriteGen::Absent) => true,
        (BlasDepWriteGen::Known(a), BlasDepWriteGen::Known(b)) => a == b,
        _ => false,
    }
}

/// Maximum title-buffer byte span hashed on CPU for unchanged PERFORM_UPDATE reuse (fail closed above).
const MAX_CPU_HASH_BYTES: usize = 1024 * 1024;
/// Bounded history of GPU buffer write intervals `[start, end)` tracked for BLAS reuse soundness.
const MAX_TRACKED_WRITE_SPANS: usize = 4096;

/// Cap on pool-scoped unbounded write ranges; overflow fails closed to the global watermark.
const MAX_TRACKED_UNBOUNDED_POOLS: usize = 256;

/// Result of querying [`GpuBufferWriteTracker`] for a byte range `[gpu_start, gpu_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RangeWriteStatus {
    /// True if any overlapping GPU write (explicit, unbounded, or evicted) occurred after `since_epoch`.
    pub(crate) written_since: bool,
    /// Highest submission completion serial (`crate::gfx::work_done` mark) among all overlapping
    /// (explicit, unbounded, or evicted) GPU writes across tracker history (`0` if never GPU-written).
    pub(crate) latest_serial: u64,
    /// True if an overlapping **explicit bounded** (or evicted) GPU write occurred after `since_epoch`.
    pub(crate) explicit_written_since: bool,
    /// Highest completion serial among overlapping **explicit bounded** (or evicted) GPU writes (`0` if none).
    pub(crate) explicit_latest_serial: u64,
}

/// Fail-closed GPU buffer write-span tracker keyed on Metal GPU virtual address ranges `[start, end)`.
///
/// Deduplicates repeated writes to the same `(gpu_start, gpu_end)` interval so steady-state frame
/// loops do not trigger false ring eviction. Unbounded/untracked writes and evicted spans advance
/// monotonic watermarks so queries fail closed rather than skipping a refit when a GPU write could
/// overlap or still be in flight. Prefer [`Self::record_unbounded_pools`] when writer reach is known.
#[derive(Default)]
pub(crate) struct GpuBufferWriteTracker {
    epoch: u64,
    /// Global fail-closed watermark when writer reach cannot be scoped to pools.
    unbounded_epoch: u64,
    unbounded_serial: u64,
    /// Pool-scoped unbounded writes: `(gpu_start, gpu_end) -> (epoch, submit_mark)`.
    unbounded_pools: HashMap<(u64, u64), (u64, u64)>,
    evicted_epoch: u64,
    evicted_serial: u64,
    /// Deduplicated `(gpu_start, gpu_end) -> (epoch, submit_mark)` table.
    spans: HashMap<(u64, u64), (u64, u64)>,
}

impl GpuBufferWriteTracker {
    #[inline]
    pub(crate) fn current_epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn record_spans(&mut self, spans: &[(u64, u64)], submit_mark: u64) {
        let mut bumped = false;
        for &(start, end) in spans {
            if start >= end {
                continue;
            }
            if !bumped {
                self.epoch = self.epoch.wrapping_add(1).max(1);
                bumped = true;
            }
            if let Some(entry) = self.spans.get_mut(&(start, end)) {
                entry.0 = self.epoch;
                entry.1 = entry.1.max(submit_mark);
                continue;
            }
            if self.spans.len() >= MAX_TRACKED_WRITE_SPANS
                && let Some((&oldest_key, &(ep, ser))) =
                    self.spans.iter().min_by_key(|(_, v)| v.0)
            {
                self.spans.remove(&oldest_key);
                self.evicted_epoch = self.evicted_epoch.max(ep);
                self.evicted_serial = self.evicted_serial.max(ser);
            }
            self.spans.insert((start, end), (self.epoch, submit_mark));
        }
    }

    pub(crate) fn record_span(&mut self, gpu_start: u64, gpu_end: u64, submit_mark: u64) {
        if gpu_start < gpu_end {
            self.record_spans(&[(gpu_start, gpu_end)], submit_mark);
        }
    }

    /// Fail-closed: writer reach is unknown — every buffer is possibly written.
    pub(crate) fn record_unbounded(&mut self, submit_mark: u64) {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.unbounded_epoch = self.epoch;
        self.unbounded_serial = self.unbounded_serial.max(submit_mark);
    }

    /// Scope an unbounded write to reachable pool ranges `[start, end)`.
    /// Empty/invalid `pools` or scoped-table overflow fails closed like [`Self::record_unbounded`].
    pub(crate) fn record_unbounded_pools(&mut self, pools: &[(u64, u64)], submit_mark: u64) {
        let mut any = false;
        for &(start, end) in pools {
            if start < end {
                any = true;
                break;
            }
        }
        if !any {
            self.record_unbounded(submit_mark);
            return;
        }
        self.epoch = self.epoch.wrapping_add(1).max(1);
        for &(start, end) in pools {
            if start >= end {
                continue;
            }
            if let Some(entry) = self.unbounded_pools.get_mut(&(start, end)) {
                entry.0 = self.epoch;
                entry.1 = entry.1.max(submit_mark);
                continue;
            }
            if self.unbounded_pools.len() >= MAX_TRACKED_UNBOUNDED_POOLS {
                // Cannot prove which pool to drop — poison globally rather than under-report.
                self.unbounded_epoch = self.epoch;
                self.unbounded_serial = self.unbounded_serial.max(submit_mark);
                return;
            }
            self.unbounded_pools
                .insert((start, end), (self.epoch, submit_mark));
        }
    }

    pub(crate) fn query_range(
        &self,
        gpu_start: u64,
        gpu_end: u64,
        since_epoch: u64,
    ) -> RangeWriteStatus {
        if gpu_start >= gpu_end {
            return RangeWriteStatus {
                written_since: false,
                latest_serial: 0,
                explicit_written_since: false,
                explicit_latest_serial: 0,
            };
        }
        let mut explicit_written_since = self.evicted_epoch > since_epoch;
        let mut explicit_latest_serial = self.evicted_serial;
        for (&(s, e), &(ep, ser)) in &self.spans {
            if s < gpu_end && gpu_start < e {
                explicit_latest_serial = explicit_latest_serial.max(ser);
                if ep > since_epoch {
                    explicit_written_since = true;
                }
            }
        }
        // Global unbounded still poisons every range; scoped pools only when they overlap.
        let mut unbounded_written = self.unbounded_epoch > since_epoch;
        let mut unbounded_serial = self.unbounded_serial;
        for (&(s, e), &(ep, ser)) in &self.unbounded_pools {
            if s < gpu_end && gpu_start < e {
                unbounded_serial = unbounded_serial.max(ser);
                if ep > since_epoch {
                    unbounded_written = true;
                }
            }
        }
        let written_since = explicit_written_since || unbounded_written;
        let latest_serial = explicit_latest_serial.max(unbounded_serial);
        RangeWriteStatus {
            written_since,
            latest_serial,
            explicit_written_since,
            explicit_latest_serial,
        }
    }
}

/// Element byte width for supported `MTLAttributeFormat` vertex position encodings.
#[inline]
fn vertex_format_bytes(format: u32) -> Option<usize> {
    // Raw `MTLAttributeFormat` values: Float2=29, Float3=30, Float4=31, Half2=25, Half3=26, Half4=27,
    // Short2Normalized=21, Short4Normalized=23, UShort2Normalized=17, UShort4Normalized=19.
    match format {
        30 => Some(12),
        29 => Some(8),
        31 => Some(16),
        25 | 17 | 21 => Some(4),
        26 => Some(6),
        27 | 19 | 23 => Some(8),
        _ => None,
    }
}

/// Exact byte length read by Metal for `g`'s vertex array (`(count - 1) * stride + elem`).
#[inline]
fn vertex_span_bytes(g: &LiveTriangleGeom<'_>) -> Option<usize> {
    if g.vertex_count == 0 {
        return Some(0);
    }
    if g.vertex_stride == 0 {
        return None;
    }
    let elem = vertex_format_bytes(g.vertex_format)?;
    let last = (g.vertex_count as usize)
        .checked_sub(1)?
        .checked_mul(g.vertex_stride)?;
    last.checked_add(elem)
}

/// Exact byte length read by Metal for `g`'s index array.
#[inline]
fn index_span_bytes(g: &LiveTriangleGeom<'_>) -> Option<usize> {
    if g.index_count < 3 || g.index.is_none() {
        return Some(0);
    }
    let stride = usize::try_from(g.index_stride).ok()?;
    if stride != 2 && stride != 4 {
        return None;
    }
    (g.index_count as usize).checked_mul(stride)
}

/// Structural signature of live Metal geometry bindings (catches offset/stride/count/format/flag/buffer changes).
pub(crate) fn live_geom_sig(geometries: &[LiveTriangleGeom<'_>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    geometries.len().hash(&mut h);
    for g in geometries {
        g.vertex.gpuAddress().hash(&mut h);
        g.vertex_offset.hash(&mut h);
        g.vertex_stride.hash(&mut h);
        g.vertex_count.hash(&mut h);
        g.vertex_format.hash(&mut h);
        match g.index {
            Some((b, off)) => {
                1u8.hash(&mut h);
                b.gpuAddress().hash(&mut h);
                off.hash(&mut h);
            }
            None => 0u8.hash(&mut h),
        }
        g.index_stride.hash(&mut h);
        g.index_count.hash(&mut h);
        match g.transform {
            Some((b, off)) => {
                1u8.hash(&mut h);
                b.gpuAddress().hash(&mut h);
                off.hash(&mut h);
            }
            None => 0u8.hash(&mut h),
        }
        g.opaque.hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
static TEST_CPU_HASH_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn test_cpu_hash_calls() -> u64 {
    TEST_CPU_HASH_CALLS.load(Ordering::Relaxed)
}

/// Collision-resistant 64-bit content digest over a quiescent shared Metal buffer sub-range.
fn hash_shared_buf_range(
    buf: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    byte_len: usize,
) -> Option<u64> {
    #[cfg(test)]
    TEST_CPU_HASH_CALLS.fetch_add(1, Ordering::Relaxed);
    if byte_len == 0 || byte_len > MAX_CPU_HASH_BYTES {
        return None;
    }
    if buf.storageMode() != MTLStorageMode::Shared {
        return None;
    }
    let end = offset.checked_add(byte_len)?;
    if end > buf.length() {
        return None;
    }
    // SAFETY: `StorageModeShared` buffer contents are CPU-readable and `[offset, end)` is within
    // `buf.length()`. Copy through volatile reads into a local stack buffer before hashing so a
    // concurrently executing unrelated GPU pass cannot cause a Rust data-race UB on `&[u8]`.
    let mut hasher = blake3::Hasher::new();
    let base = unsafe { buf.contents().as_ptr().cast::<u8>().add(offset) };
    let mut chunk = [0u8; 4096];
    let mut pos = 0usize;
    while pos < byte_len {
        let take = (byte_len - pos).min(chunk.len());
        let words = take / 8;
        let dst_u64 = chunk.as_mut_ptr().cast::<u64>();
        let src_u64 = unsafe { base.add(pos).cast::<u64>() };
        for i in 0..words {
            unsafe {
                dst_u64
                    .add(i)
                    .write(std::ptr::read_volatile(src_u64.add(i)));
            }
        }
        for i in (words * 8)..take {
            unsafe {
                chunk[i] = std::ptr::read_volatile(base.add(pos + i));
            }
        }
        hasher.update(&chunk[..take]);
        pos += take;
    }
    let digest = hasher.finalize();
    let mut lo = [0u8; 8];
    lo.copy_from_slice(&digest.as_bytes()[..8]);
    let mut hi = [0u8; 8];
    hi.copy_from_slice(&digest.as_bytes()[8..16]);
    let mixed = u64::from_le_bytes(lo) ^ u64::from_le_bytes(hi).rotate_left(17) ^ (byte_len as u64);
    // Keep title digests distinct from `DECODED_IMMUTABLE_WRITE_GEN` (1).
    Some(if mixed == DECODED_IMMUTABLE_WRITE_GEN {
        mixed ^ 0x9E37_79B9_7F4A_7C15
    } else {
        mixed
    })
}

/// Resolved write-gen and GPU-write status for one title buffer dependency.
struct DepResolution {
    /// Strict write-gen (`Unknown` whenever any overlapping OR unbounded GPU write is still in flight).
    strict_gen: BlasDepWriteGen,
    /// True if any overlapping explicit, evicted, or unbounded write happened since `prev_epoch`.
    #[cfg(test)]
    written_since: bool,
}

/// Resolve one title-buffer dependency `[offset, offset + byte_len)`:
/// - Checks [`GpuBufferWriteTracker`] for overlapping explicit, evicted, and unbounded writes.
/// - Requires strict GPU quiescence BEFORE running volatile `blake3` hashing so in-flight
///   unbounded GPU work never wastes CPU cycles hashing dynamic vertex/index buffers whose
///   digests would immediately be discarded as `Unknown`.
fn resolve_title_dep(
    tracker: &GpuBufferWriteTracker,
    buf: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    byte_len: usize,
    prev_epoch: Option<u64>,
    work_done: impl Fn(u64) -> bool,
) -> DepResolution {
    let Some(end) = offset.checked_add(byte_len) else {
        return DepResolution {
            strict_gen: BlasDepWriteGen::Unknown,
            #[cfg(test)]
            written_since: true,
        };
    };
    if end > buf.length() {
        return DepResolution {
            strict_gen: BlasDepWriteGen::Unknown,
            #[cfg(test)]
            written_since: true,
        };
    }
    // Resolve GPU-VA first so pool-scoped unbounded writes only poison overlapping buffers;
    // a global (unknown-pool) unbounded still lands in `status.latest_serial` for every range.
    let gpu_start = buf.gpuAddress().saturating_add(offset as u64);
    let gpu_end = gpu_start.saturating_add(byte_len as u64);
    let status = tracker.query_range(gpu_start, gpu_end, prev_epoch.unwrap_or(0));
    let written_since = prev_epoch.is_some() && status.written_since;
    // serial 0 means "never written" or "write recorded without a completable mark": only the
    // former is quiescent. A post-build write with mark 0 stays Unknown (fail closed).
    let strict_quiescent = if status.latest_serial == 0 {
        !written_since
    } else {
        work_done(status.latest_serial)
    };
    if !strict_quiescent {
        return DepResolution {
            strict_gen: BlasDepWriteGen::Unknown,
            #[cfg(test)]
            written_since,
        };
    }
    let strict_gen = match hash_shared_buf_range(buf, offset, byte_len) {
        Some(d) => BlasDepWriteGen::Known(d),
        None => BlasDepWriteGen::Unknown,
    };
    DepResolution {
        strict_gen,
        #[cfg(test)]
        written_since,
    }
}

struct GeomDepSummary {
    strict_gens: BlasGeomWriteGens,
    #[cfg(test)]
    any_written_since: bool,
}

fn inspect_geom_deps_with_work_done(
    cache: &BvhMetalCache,
    g: &LiveTriangleGeom<'_>,
    prev_epoch: Option<u64>,
    work_done: impl Fn(u64) -> bool + Copy,
) -> GeomDepSummary {
    #[cfg(test)]
    let mut any_written_since = false;
    let v_strict = if g.vertex_count == 0 {
        BlasDepWriteGen::Absent
    } else if cache.is_decoded_vertex_buf(g.vertex) {
        BlasDepWriteGen::Known(DECODED_IMMUTABLE_WRITE_GEN)
    } else if let Some(vlen) = vertex_span_bytes(g) {
        let r = resolve_title_dep(
            &cache.gpu_writes,
            g.vertex,
            g.vertex_offset,
            vlen,
            prev_epoch,
            work_done,
        );
        #[cfg(test)]
        {
            any_written_since |= r.written_since;
        }
        r.strict_gen
    } else {
        BlasDepWriteGen::Unknown
    };
    let i_strict = if g.index_count < 3 || g.index.is_none() {
        BlasDepWriteGen::Absent
    } else if g
        .index
        .as_ref()
        .is_some_and(|(b, _)| cache.is_decoded_index_buf(b))
    {
        BlasDepWriteGen::Known(DECODED_IMMUTABLE_WRITE_GEN)
    } else if let (Some((ibuf, ioff)), Some(ilen)) = (g.index, index_span_bytes(g)) {
        let r = resolve_title_dep(
            &cache.gpu_writes,
            ibuf,
            ioff,
            ilen,
            prev_epoch,
            work_done,
        );
        #[cfg(test)]
        {
            any_written_since |= r.written_since;
        }
        r.strict_gen
    } else {
        BlasDepWriteGen::Unknown
    };
    let t_strict = match g.transform {
        None => BlasDepWriteGen::Absent,
        Some((tbuf, toff)) => {
            let r = resolve_title_dep(
                &cache.gpu_writes,
                tbuf,
                toff,
                48,
                prev_epoch,
                work_done,
            );
            #[cfg(test)]
            {
                any_written_since |= r.written_since;
            }
            r.strict_gen
        }
    };
    GeomDepSummary {
        strict_gens: BlasGeomWriteGens {
            vertex: v_strict,
            index: i_strict,
            transform: t_strict,
        },
        #[cfg(test)]
        any_written_since,
    }
}

/// Infer write gens for all geometry inputs:
/// - Decoded uploads stay O(1) (`DECODED_IMMUTABLE_WRITE_GEN`).
/// - Shared title buffers (verts/indices/transforms) combine exact GPU write-range tracking with
///   quiescent `blake3` content digests, failing closed on any overlapping/in-flight/unbounded write.
#[cfg(test)]
pub(crate) fn infer_geom_write_gens_with_work_done(
    cache: &BvhMetalCache,
    g: &LiveTriangleGeom<'_>,
    prev_epoch: Option<u64>,
    work_done: impl Fn(u64) -> bool + Copy,
) -> (BlasGeomWriteGens, bool) {
    let summary = inspect_geom_deps_with_work_done(cache, g, prev_epoch, work_done);
    (summary.strict_gens, summary.any_written_since)
}

/// Infer write gens from decoded-upload identity only (fail-closed `Unknown` for title buffers).
pub(crate) fn infer_geom_write_gens(
    cache: &BvhMetalCache,
    g: &LiveTriangleGeom<'_>,
) -> BlasGeomWriteGens {
    let vertex = if g.vertex_count == 0 {
        BlasDepWriteGen::Absent
    } else if cache.is_decoded_vertex_buf(g.vertex) {
        BlasDepWriteGen::Known(DECODED_IMMUTABLE_WRITE_GEN)
    } else {
        BlasDepWriteGen::Unknown
    };
    let index = if g.index_count < 3 || g.index.is_none() {
        BlasDepWriteGen::Absent
    } else if g
        .index
        .as_ref()
        .is_some_and(|(b, _)| cache.is_decoded_index_buf(b))
    {
        BlasDepWriteGen::Known(DECODED_IMMUTABLE_WRITE_GEN)
    } else {
        BlasDepWriteGen::Unknown
    };
    let transform = if g.transform.is_none() {
        BlasDepWriteGen::Absent
    } else {
        BlasDepWriteGen::Unknown
    };
    BlasGeomWriteGens {
        vertex,
        index,
        transform,
    }
}

/// True when every geom dependency is Absent or immutable-decoded Known (no title/GPU/alias inputs).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn geometries_are_immutable_decoded(
    cache: &BvhMetalCache,
    geometries: &[LiveTriangleGeom<'_>],
) -> bool {
    if geometries.is_empty() {
        return false;
    }
    let gens: Vec<BlasGeomWriteGens> = geometries
        .iter()
        .map(|g| infer_geom_write_gens(cache, g))
        .collect();
    // Self-compare: Unknown≠Unknown under fail-closed rules, so this rejects any untracked dep.
    blas_write_gens_allow_unchanged_reuse(&gens, &gens)
}

/// Fingerprint of normalized Metal TLAS inputs (instance descriptors + child RIDs + BLAS gens).
/// Child resource ids catch PERFORM_UPDATE ring-slot BLAS swaps that keep the same content hash.
pub(crate) fn tlas_metal_fingerprint(
    records: &[MTLAccelerationStructureUserIDInstanceDescriptor],
    child_rids: &[u64],
    blas_gens: &[u64],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    records.len().hash(&mut h);
    for r in records {
        for col in &r.transformationMatrix.columns {
            col.x.to_bits().hash(&mut h);
            col.y.to_bits().hash(&mut h);
            col.z.to_bits().hash(&mut h);
        }
        r.options.bits().hash(&mut h);
        r.mask.hash(&mut h);
        r.intersectionFunctionTableOffset.hash(&mut h);
        r.accelerationStructureIndex.hash(&mut h);
        r.userID.hash(&mut h);
    }
    child_rids.hash(&mut h);
    blas_gens.hash(&mut h);
    h.finish()
}

/// `BAREMETAL_METAL_RT_TLAS_USAGE`: PreferFastIntersection (default), `fast` = PreferFastBuild, `none`.
fn tlas_usage() -> MTLAccelerationStructureUsage {
    static USAGE: std::sync::OnceLock<MTLAccelerationStructureUsage> = std::sync::OnceLock::new();
    *USAGE.get_or_init(|| match std::env::var("BAREMETAL_METAL_RT_TLAS_USAGE").as_deref() {
        Ok("fast") => MTLAccelerationStructureUsage::PreferFastBuild,
        Ok("none") => MTLAccelerationStructureUsage::None,
        _ => MTLAccelerationStructureUsage::PreferFastIntersection,
    })
}

/// Default periodic full-rebuild cadence for dynamic BLASes (`WinMac #187`: prevents ~1.8×
/// BVH traversal decay across repeated `refit()` calls). `0` disables periodic rebuild.
const BLAS_REBUILD_CADENCE_DEFAULT: u32 = 64;

#[cfg(test)]
std::thread_local! {
    static TLAS_REFIT_CADENCE_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static BLAS_REBUILD_CADENCE_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_tlas_refit_cadence_for_test(cadence: Option<u32>) {
    TLAS_REFIT_CADENCE_OVERRIDE.with(|c| c.set(cadence));
}

#[cfg(test)]
pub(crate) fn set_blas_rebuild_cadence_for_test(cadence: Option<u32>) {
    BLAS_REBUILD_CADENCE_OVERRIDE.with(|c| c.set(cadence));
}

/// Parses `BAREMETAL_METAL_RT_TOP_REFIT`: default `0` (off, exact no-op); `N >= 2` refits
/// `N - 1` consecutive TLAS updates and performs a full `PreferFastIntersection` rebuild on the `N`th.
pub(crate) fn parse_tlas_refit_cadence(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(0)
}

fn tlas_refit_cadence() -> u32 {
    #[cfg(test)]
    if let Some(n) = TLAS_REFIT_CADENCE_OVERRIDE.with(Cell::get) {
        return n;
    }
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        parse_tlas_refit_cadence(
            std::env::var("BAREMETAL_METAL_RT_TOP_REFIT")
                .ok()
                .as_deref(),
        )
    })
}

/// Parses `BAREMETAL_METAL_BLAS_REBUILD_CADENCE`: default `64`, `0` disables periodic rebuild.
pub(crate) fn parse_blas_rebuild_cadence(raw: Option<&str>) -> u32 {
    match raw.map(str::trim) {
        Some("0") => 0,
        Some(s) => s.parse::<u32>().unwrap_or(BLAS_REBUILD_CADENCE_DEFAULT),
        None => BLAS_REBUILD_CADENCE_DEFAULT,
    }
}

fn blas_rebuild_cadence() -> u32 {
    #[cfg(test)]
    if let Some(n) = BLAS_REBUILD_CADENCE_OVERRIDE.with(Cell::get) {
        return n;
    }
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        parse_blas_rebuild_cadence(
            std::env::var("BAREMETAL_METAL_BLAS_REBUILD_CADENCE")
                .ok()
                .as_deref(),
        )
    })
}

/// Returns `true` when an existing refittable TLAS is eligible to `refitAccelerationStructure`
/// instead of doing a full build. Fails closed to full build (`false`) on flag-off (`cadence < 2`),
/// cadence boundary (`prev_refit_count + 1 >= cadence`), instance count mismatch, child BLAS
/// set/size/index topology mismatch, or invalid refit sizes/scratch.
#[inline]
pub(crate) fn should_refit_tlas(
    cadence: u32,
    prev_refit_count: u32,
    has_prev_refittable: bool,
    same_instance_count: bool,
    same_topology: bool,
    sizes_ok: bool,
) -> bool {
    cadence >= 2
        && has_prev_refittable
        && prev_refit_count.saturating_add(1) < cadence
        && same_instance_count
        && same_topology
        && sizes_ok
}

/// Returns `true` when a dynamic BLAS has reached its periodic full-rebuild cadence (`N` updates
/// since the last full build). Returns `false` when disabled (`cadence == 0`).
#[inline]
pub(crate) fn should_force_blas_rebuild(prev_refit_count: u32, cadence: u32) -> bool {
    cadence > 0 && prev_refit_count.saturating_add(1) >= cadence
}

/// Topology + child-set/size fingerprint for Metal TLAS refit eligibility.
/// Allows dynamic BLAS ring-slot swaps of the same guest VA and AS size, while failing closed on
/// any child BLAS set/order/size change or instance-to-BLAS index / active-mask flip.
fn tlas_refit_topology_hash(
    records: &[MTLAccelerationStructureUserIDInstanceDescriptor],
    children: &[AccelerationStructure],
    child_vas: &[u64],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    records.len().hash(&mut h);
    children.len().hash(&mut h);
    child_vas.len().hash(&mut h);
    for (child, &va) in children.iter().zip(child_vas.iter()) {
        va.hash(&mut h);
        child.size().hash(&mut h);
    }
    for r in records {
        r.accelerationStructureIndex.hash(&mut h);
        (r.mask == 0).hash(&mut h);
    }
    h.finish()
}

/// AS-encoder batch kind: BLAS↔TLAS always splits (AGX overlap); same-phase may share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsEncoderPhase {
    Blas,
    Tlas,
}

/// Next per-job scratch `(offset, next_cursor)`; 256 B aligned, wraps to 0 above `cap`.
pub(crate) fn plan_scratch_offset(cursor: usize, needed: usize, cap: usize) -> (usize, usize) {
    let aligned = needed.max(1).div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN;
    if cursor.saturating_add(aligned) <= cap {
        (cursor, cursor + aligned)
    } else {
        (0, aligned.min(cap))
    }
}

/// `BAREMETAL_HW_RT_FORCE_OPAQUE=1`: sets Opaque only when guest left both flags unset (default OFF); does not clear NonOpaque — use `FAR_OPAQUE_RADIUS`/`STATIC_OPAQUE` for that.
fn hw_rt_force_opaque() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_HW_RT_FORCE_OPAQUE").as_deref() == Ok("1"))
}

/// `BAREMETAL_METAL_BLAS_REFIT_FAST_INTERSECT=1`: dynamic refit BLASes use
/// `Refit | PreferFastIntersection` instead of `Refit | PreferFastBuild` (default OFF).
fn blas_refit_fast_intersect() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_METAL_BLAS_REFIT_FAST_INTERSECT").as_deref() == Ok("1")
    })
}

fn blas_refit_usage() -> MTLAccelerationStructureUsage {
    if blas_refit_fast_intersect() {
        MTLAccelerationStructureUsage::Refit | MTLAccelerationStructureUsage::PreferFastIntersection
    } else {
        MTLAccelerationStructureUsage::Refit | MTLAccelerationStructureUsage::PreferFastBuild
    }
}

fn map_live_instance_options(
    flags: u8,
    force_opaque: bool,
) -> MTLAccelerationStructureInstanceOptions {
    let options =
        MTLAccelerationStructureInstanceOptions::from_bits_truncate(u32::from(flags) & 0x0f);
    let options = if options.contains(
        MTLAccelerationStructureInstanceOptions::Opaque
            | MTLAccelerationStructureInstanceOptions::NonOpaque,
    ) {
        options.difference(MTLAccelerationStructureInstanceOptions::Opaque)
    } else {
        options
    };
    if force_opaque && !options.contains(MTLAccelerationStructureInstanceOptions::NonOpaque) {
        options | MTLAccelerationStructureInstanceOptions::Opaque
    } else {
        options
    }
}

struct PendingCompactSize {
    guest_va: u64,
    content_hash: u64,
    structure: AccelerationStructure,
    orig_size: usize,
    slot: usize,
}

struct CompactSizeBatch {
    signal_val: u64,
    buf: SharedBuffer,
    entries: Vec<PendingCompactSize>,
}

/// Cached Metal acceleration structures keyed by guest VA + content hash (#745 E3.1).
#[derive(Default)]
pub struct BvhMetalCache {
    /// Live BLASes keyed by (guest VA, content hash). Shared via `Rc` so compacting
    /// copies (`A → B → C`) keep the Metal AS alive after the root VA is overwritten.
    bottom: HashMap<(u64, u64), Rc<MetalBvh>>,
    /// Guest VA → last content hash, so a new hash drops the stale entry.
    bottom_generation: HashMap<u64, u64>,
    /// Guest VA → last TLAS-reference generation (LRU; higher = more recent).
    bottom_lru: HashMap<u64, u64>,
    /// Live TLAS guest VA → BLAS VAs (and alias roots) referenced by its current instances;
    /// protected from BLAS eviction so active scene geometry is never dropped.
    tlas_blas_refs: HashMap<u64, Vec<u64>>,
    /// Monotonic tick bumped on every TLAS reference / ensure touch.
    blas_touch_gen: u64,
    /// Compact/copy/rehydrate aliases: `dst → root` (chains resolve to the root VA).
    blas_alias: HashMap<u64, u64>,
    /// Reverse ref-count of alias roots (`root → count` of `dst` entries pointing at `root`) so
    /// `clear_blas_alias` is O(1) on dynamic BLAS refits instead of scanning all `blas_alias`.
    blas_alias_targets: HashMap<u64, u32>,
    /// Guest VA → geometry-descriptor signature for static BLAS input dedup.
    blas_sig: HashMap<u64, u64>,
    top: HashMap<(u64, u64), MetalTlas>,
    top_generation: HashMap<u64, u64>,
    /// Highest-instance-count TLAS key (for `BAREMETAL_HW_RT` / `USER_HW_RT_TLAS` bind).
    latest_top: Option<(u64, u64)>,
    /// Peak instance count among TLASes considered for `latest_top` this process.
    tlas_max_instances: u64,
    /// Zero-instance TLAS so Metal never sees a null `gpuResourceID` before the first rebuild.
    empty_top: Option<MetalTlas>,
    /// 64 B IR AS header + zeroed contribution[] (MSC STRUCTURE heap entry points here).
    ir_as_header: Option<SharedBuffer>,
    ir_as_header_rid: u64,
    /// VRT1 multi-slot ring: 4 partitions × 9 packed 64 B IR headers (0=empty, 1..=8=live).
    vrt1_headers: Option<SharedBuffer>,
    /// Desired resource id for each VRT1 slot (latest CPU state).
    vrt1_rids: [u64; VRT1_HEADER_COUNT],
    /// Resource ids last written into each of the 4 ring partitions.
    vrt1_ring_rids: [[u64; VRT1_HEADER_COUNT]; VRT1_HEADER_RING],
    /// Active ring partition index (`0..VRT1_HEADER_RING`) for the current GPU submission.
    vrt1_ring_cursor: usize,
    /// `guest_va → slot 1..=8` for live TLASes (title builds ~5 TLASes/frame).
    tlas_slots: HashMap<u64, u32>,
    /// Slot `1..=8` → guest VA currently owning that VRT1 stub / IR header.
    slot_to_guest: [Option<u64>; VRT1_HEADER_COUNT],
    /// Next slot to steal when all 1..=8 are taken (round-robin).
    vrt1_steal: u32,
    /// Reusable private scratch for batched live AS builds (grown on demand, capped).
    scratch: Option<SharedBuffer>,
    /// Byte cursor into [`Self::scratch`] for the next per-job range (`RT_SCRATCH_PER_JOB`).
    pending_scratch_cursor: usize,
    /// Bumped whenever [`Self::scratch`] is replaced with a new `MTLBuffer`.
    scratch_generation: u64,
    /// Generation of `scratch` referenced by commands in the open `pending_cb` (if any).
    pending_scratch_gen: Option<u64>,
    /// Cached Xbox-decoded vertex/index uploads with LRU ticks + byte budget.
    decoded_uploads: HashMap<u64, (SharedBuffer, Option<SharedBuffer>, Cell<u64>)>,
    decoded_uploads_bytes: usize,
    /// O(1) set of live `decoded_uploads` vertex MTLBuffer pointers for `is_decoded_vertex_buf`.
    decoded_vertex_ptrs: HashSet<usize>,
    /// O(1) set of decoded index MTLBuffer pointers (paired uploads + meshlet-only).
    decoded_index_ptrs: HashSet<usize>,
    /// Monotonic tick for LRU partial eviction of decoded uploads.
    decoded_upload_tick: Cell<u64>,
    /// Last proven write gens per BLAS guest VA (unchanged PERFORM_UPDATE reuse).
    blas_write_gens: HashMap<u64, Vec<BlasGeomWriteGens>>,
    /// Structural signature of live Metal geometry bindings per BLAS guest VA.
    blas_live_sig: HashMap<u64, u64>,
    /// `gpu_writes.current_epoch()` at the last proven build/refit/skip of each BLAS guest VA.
    blas_build_epoch: HashMap<u64, u64>,
    /// Fail-closed GPU buffer write-range tracker for unchanged PERFORM_UPDATE reuse.
    gpu_writes: GpuBufferWriteTracker,
    /// Cached meshlet-only index uploads + `used` vertex count (`max_idx + 1`) + LRU tick.
    decoded_index_uploads: HashMap<u64, (SharedBuffer, u32, Cell<u64>)>,
    decoded_index_bytes: usize,
    /// Per-dynamic-VA 4-deep ring of refit destination BLASes (zero in-flight read/refit race).
    blas_refit_pool: HashMap<u64, BlasRefitRing>,
    /// Monotonic frame counter incremented by [`Self::advance_frame`] for idle refit-ring trimming.
    frame_tick: u64,
    /// Last observed `crate::metal::frame_epoch()` so `flush_pending_builds` advances once per frame.
    last_seen_frame_epoch: u64,
    /// VF6 GPU sanitize (lazy; None when off or kernels unavailable).
    sanitize: Option<SanitizePass>,
    sanitize_init: bool,
    /// Open batched AS-build command buffer (committed by [`Self::flush_pending_builds`]).
    pending_cb: Option<CommandBuffer>,
    pending_encoder: Option<AccelEncoder>,
    /// Phase of [`Self::pending_encoder`] (`None` when no encoder is open).
    pending_encoder_phase: Option<AsEncoderPhase>,
    /// Open VF6 sanitize compute encoder (left open across dynamic BLAS refits; ended once before BLAS AS).
    pending_compute_encoder: Option<ComputeEncoder>,
    /// BLAS build/refit ops queued while [`Self::pending_compute_encoder`] is open (drained into one AS encoder).
    pending_blas_ops: Vec<PendingBlasOp>,
    /// Queue retained for draining [`Self::pending_blas_ops`] from [`Self::flush_pending_builds`].
    pending_drain_queue: Option<Retained<CommandQueue>>,
    /// Reused Metal queue for batched live AS builds (avoids allocating a queue per BLAS/TLAS).
    build_queue: Option<Retained<CommandQueue>>,
    /// Cross-queue GPU fence: `build_queue` signals; compute/render RTGI waits (`MTLSharedEvent`).
    build_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    /// Monotonic value last signaled on [`Self::build_event`] (0 = never signaled).
    build_serial: AtomicU64,
    /// Reverse GPU fence (zero CPU stall): title queue signals after skinning; `build_queue` waits.
    pre_build_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    pre_build_serial: u64,
    pending_pre_wait: u64,
    /// Highest `pre_build_event` value already waited on by a committed or open `build_queue` CB.
    max_build_queue_pre_wait: u64,
    /// True when the latest `pre_build_event` signal took the Metal 3 / QFO `async_encode` path.
    pre_build_async_pending: bool,
    /// Per-queue last ordered `(order_seq, m3_submit_epoch, submitted_count)` and its
    /// `pre_build_event` serial so repeated `hw_rt_order_after_queue` calls with zero intervening
    /// submissions avoid redundant signals and CB splits.
    ordered_queue_tips: HashMap<usize, ((u64, u64, u64), u64)>,
    /// 4-deep ring of dedicated RT `MTLResidencySet`s holding VRT1 headers + live TLASes + live BLAS children.
    /// Replaces ~50k per-frame ObjC `useResource` calls with one `cb.useResidencySet` per CB while
    /// never mutating a residency set still referenced by an in-flight GPU command buffer.
    rt_residency_sets: [Option<Retained<ProtocolObject<dyn MTLResidencySet>>>; RT_RESIDENCY_RING],
    rt_residency_retained: [Vec<Retained<AnyObject>>; RT_RESIDENCY_RING],
    rt_residency_cursor: usize,
    rt_residency_serial: u64,
    /// Sorted raw `MTLAllocation` pointers currently committed in `rt_residency_sets[rt_residency_cursor]`.
    rt_residency_active_ptrs: Vec<usize>,
    /// Retired BLAS / refit-ring acceleration structures retained until both `build_event >= build_serial`
    /// and `crate::gfx::work_done(work_mark)` hold so in-flight builds/draws cannot dereference freed ASes.
    retired_as: VecDeque<(u64, u64, AccelerationStructure)>,
    /// Queue pointer the pending CB was created on (flush if a different queue arrives).
    pending_queue: usize,
    /// Producer event value waited on when the open `pending_cb` was created (0 = none).
    pending_producer_event: u64,
    /// BLAS builds/refits encoded into the open `pending_cb` (reset on commit).
    pending_blas_count: u32,
    /// TLAS builds encoded into the open `pending_cb` (reset on commit).
    pending_tlas_count: u32,
    /// Descriptors / upload buffers retained until the pending CB is committed.
    pending_hold: Vec<Retained<AnyObject>>,
    /// Per-guest-VA 3-deep ring of reusable TLAS AS + instance descriptor buffers.
    tlas_pool: HashMap<u64, TlasRing>,
    /// Reused BLAS resolve scratch for TLAS builds (avoids per-frame `Vec` alloc).
    tlas_resolve_scratch: Vec<Option<Rc<MetalBvh>>>,
    /// Reused Metal instance-descriptor records for TLAS builds (grow-only).
    tlas_records_scratch: Vec<MTLAccelerationStructureUserIDInstanceDescriptor>,
    /// Reused BLAS generation scratch for TLAS fingerprinting (avoids 5k-element alloc per TLAS).
    tlas_blas_gens_scratch: Vec<u64>,
    /// Reused child RID scratch for TLAS fingerprinting.
    tlas_child_rids_scratch: Vec<u64>,
    /// Reused child BLAS VA scratch for TLAS refit topology fingerprinting.
    tlas_child_vas_scratch: Vec<u64>,
    /// Reused BLAS VA → child index scratch map for `collect_live_tlas_records`.
    tlas_indices_scratch: HashMap<u64, u32>,
    /// Guest VA → last Metal TLAS input fingerprint (instance descs + child RIDs + BLAS gens).
    tlas_input_fp: HashMap<u64, u64>,
    built: u64,
    cached: u64,
    /// Static BLAS rebuilds skipped (`geom_sig` match, `!is_update`).
    deduped: u64,
    /// TLAS GPU builds skipped (byte-identical Metal instance descs + BLAS gens/RIDs).
    tlas_deduped: u64,
    /// TLAS updates encoded via Metal `refitAccelerationStructure` (`BAREMETAL_METAL_RT_TOP_REFIT`).
    tlas_refitted: u64,
    /// TLAS updates encoded via Metal full `buildAccelerationStructure`.
    tlas_rebuilt: u64,
    /// In-place BLAS refits / rebuilds that reused an existing `MTLAccelerationStructure`.
    refitted: u64,
    /// Dynamic BLAS updates encoded via Metal `refitAccelerationStructure`.
    blas_refit_ops: u64,
    /// Dynamic BLAS updates forced to full `PreferFastIntersection | Refit` rebuild by cadence.
    blas_periodic_rebuilt: u64,
    /// PERFORM_UPDATE skipped: immutable decoded verts + matching content hash / geom_sig.
    refit_skipped: u64,
    /// Two-phase async static BLAS compaction: size queries encoded into the open `pending_cb`.
    pending_compact_batches: Vec<(SharedBuffer, Vec<PendingCompactSize>)>,
    /// Size-query batches committed on `build_queue`, ready once `build_event >= signal_val`.
    inflight_compact_batches: VecDeque<CompactSizeBatch>,
    /// Verified ready static BLASes waiting for the 64 MiB/drain compaction budget.
    ready_compact_entries: VecDeque<(u64, u64, AccelerationStructure, usize, usize)>,
    /// Static BLASes compacted via `copyAndCompactAccelerationStructure`.
    compacted: u64,
    /// Cumulative unified-RAM bytes saved by static BLAS compaction.
    compacted_saved_bytes: u64,
    /// TLAS content-hash misses (compact-drain cadence).
    tlas_misses: u64,
    fallback_reason: Option<Fallback>,
    fallback_counts: HashMap<Fallback, u64>,
    /// Fail-closed order / signal / build error count (blocks promotion evidence).
    order_errors: u64,
    last_summary: Option<Instant>,
}

/// Process-wide fail-closed counter for RT order/signal/build invalidations.
static HW_RT_ORDER_ERRORS: AtomicU64 = AtomicU64::new(0);

pub fn hw_rt_order_error_count() -> u64 {
    HW_RT_ORDER_ERRORS.load(Ordering::Relaxed)
}

impl Drop for BvhMetalCache {
    fn drop(&mut self) {
        self.flush_pending_builds();
        for slot in 0..RT_RESIDENCY_RING {
            if let Some(set) = self.rt_residency_sets[slot].take() {
                set.removeAllAllocations();
                set.commit();
            }
            self.rt_residency_retained[slot].clear();
        }
        self.rt_residency_active_ptrs.clear();
        self.retired_as.clear();
    }
}

/// Returns `true` only once both the AS build queue (`signaled_build_serial >= build_serial`)
/// and the main command queues (`work_done`) have completed past retirement.
#[inline]
fn retired_as_ready(build_serial: u64, signaled_build_serial: u64, work_done: bool) -> bool {
    signaled_build_serial >= build_serial && work_done
}

/// Drain entries from the front of `queue` whose `(build_serial, work_mark)` have both completed.
fn drain_retired_queue<T>(
    queue: &mut VecDeque<(u64, u64, T)>,
    signaled_build_serial: u64,
    mut is_work_done: impl FnMut(u64) -> bool,
) -> usize {
    let mut drained = 0;
    while let Some(&(build_serial, work_mark, _)) = queue.front() {
        if !retired_as_ready(build_serial, signaled_build_serial, is_work_done(work_mark)) {
            break;
        }
        queue.pop_front();
        drained += 1;
    }
    drained
}

/// Whether `hw_rt_use_residency_set` must rebuild and commit a residency set slot.
/// Skips `removeAllAllocations` + `addAllocations_count` + `commit` when the current slot
/// already holds the exact same sorted list of retained `MTLAllocation` pointers.
#[inline]
fn rt_residency_needs_commit(
    has_current_set: bool,
    committed_sorted_ptrs: &[usize],
    next_sorted_ptrs: &[usize],
) -> bool {
    !has_current_set || committed_sorted_ptrs != next_sorted_ptrs
}

impl BvhMetalCache {
    pub fn built(&self) -> u64 {
        self.built
    }

    pub fn cached(&self) -> u64 {
        self.cached
    }

    pub fn deduped(&self) -> u64 {
        self.deduped
    }

    /// TLAS GPU builds skipped by Metal instance-descriptor + BLAS-generation fingerprint.
    pub fn tlas_deduped(&self) -> u64 {
        self.tlas_deduped
    }

    /// TLAS updates encoded via Metal `refitAccelerationStructure`.
    pub fn tlas_refitted(&self) -> u64 {
        self.tlas_refitted
    }

    /// TLAS updates encoded via Metal full `buildAccelerationStructure`.
    pub fn tlas_rebuilt(&self) -> u64 {
        self.tlas_rebuilt
    }

    pub fn refitted(&self) -> u64 {
        self.refitted
    }

    /// Dynamic BLAS updates encoded via Metal `refitAccelerationStructure`.
    pub fn blas_refit_ops(&self) -> u64 {
        self.blas_refit_ops
    }

    /// Dynamic BLAS updates forced to full `PreferFastIntersection | Refit` rebuild by periodic cadence.
    pub fn blas_periodic_rebuilt(&self) -> u64 {
        self.blas_periodic_rebuilt
    }

    /// PERFORM_UPDATE calls that skipped GPU refit (immutable decoded geometry, unchanged hash).
    pub fn refit_skipped(&self) -> u64 {
        self.refit_skipped
    }

    pub fn compacted(&self) -> u64 {
        self.compacted
    }

    pub fn compacted_saved_bytes(&self) -> u64 {
        self.compacted_saved_bytes
    }

    pub fn fallback_reason(&self) -> Option<Fallback> {
        self.fallback_reason
    }

    /// Whether a batched AS-build command buffer is open (tests: no sync between BLASes).
    pub fn has_pending_builds(&self) -> bool {
        self.pending_cb.is_some()
    }

    /// Whether an AS command encoder is open on the pending CB (same-phase batches share it).
    pub fn has_pending_as_encoder(&self) -> bool {
        self.pending_encoder.is_some()
    }

    /// Last value signaled on the AS-build shared event (0 if none yet).
    pub fn build_serial(&self) -> u64 {
        self.build_serial.load(Ordering::Acquire)
    }

    /// Shared event used to order `build_queue` ahead of RTGI compute/render queues.
    pub fn build_event(&self) -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
        self.build_event.clone()
    }

    pub fn order_errors(&self) -> u64 {
        self.order_errors
    }

    /// True once HW RT is requested or any live BLAS exists (skips write tracking when RT is off).
    #[inline]
    pub(crate) fn should_track_gpu_writes(&self) -> bool {
        !self.bottom.is_empty() || self.build_queue.is_some() || requested_mode().is_ok()
    }

    /// Record exact GPU-VA buffer write ranges from a submitted pass batch.
    #[inline]
    pub(crate) fn record_gpu_write_spans(&mut self, spans: &[(u64, u64)], submit_mark: u64) {
        self.gpu_writes.record_spans(spans, submit_mark);
    }

    /// Record one exact GPU-VA buffer write range `[gpu_start, gpu_end)`.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn record_gpu_write_span(&mut self, gpu_start: u64, gpu_end: u64, submit_mark: u64) {
        self.gpu_writes.record_span(gpu_start, gpu_end, submit_mark);
    }

    /// Fail-closed watermark for unbounded or untracked GPU buffer writes.
    #[inline]
    pub(crate) fn record_gpu_write_unbounded(&mut self, submit_mark: u64) {
        self.gpu_writes.record_unbounded(submit_mark);
    }

    /// Scope an unbounded GPU write to reachable pool ranges; empty `pools` fails closed.
    #[inline]
    pub(crate) fn record_gpu_write_unbounded_pools(
        &mut self,
        pools: &[(u64, u64)],
        submit_mark: u64,
    ) {
        self.gpu_writes.record_unbounded_pools(pools, submit_mark);
    }

    /// Test/wiring helper: query the GPU write tracker for `[gpu_start, gpu_end)`.
    #[cfg(test)]
    pub(crate) fn test_query_gpu_writes(
        &self,
        gpu_start: u64,
        gpu_end: u64,
        since_epoch: u64,
    ) -> RangeWriteStatus {
        self.gpu_writes.query_range(gpu_start, gpu_end, since_epoch)
    }

    /// Test/wiring helper: current GPU write tracker epoch.
    #[cfg(test)]
    pub(crate) fn test_gpu_write_epoch(&self) -> u64 {
        self.gpu_writes.current_epoch()
    }

    /// Drop BLAS/TLAS live entries at `guest_va` so a failed rebuild cannot reuse stale geometry.
    pub fn invalidate_guest_as(&mut self, guest_va: u64) {
        self.drop_guest_as(guest_va, true);
    }

    /// Drop BLAS/TLAS whose guest VAs fall in released-pool `ranges`. Skips BLASes still
    /// referenced by a live TLAS (same protection as cap-driven eviction). Pool release must
    /// not bump order-error counters.
    pub fn invalidate_guest_as_in_ranges(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let in_range = |va: u64| ranges.iter().any(|&(lo, hi)| va >= lo && va < hi);

        // Drop in-range TLASes first so their BLAS refs stop protecting.
        let tlas_vas: Vec<u64> = self
            .top_generation
            .keys()
            .copied()
            .filter(|&va| in_range(va))
            .collect();
        for va in tlas_vas {
            self.drop_guest_as(va, false);
        }

        let protected = blas_eviction_protected(&self.tlas_blas_refs, &self.blas_alias, None);
        let blas_vas: Vec<u64> = self
            .bottom_generation
            .keys()
            .copied()
            .filter(|va| in_range(*va) && !protected.contains(va))
            .collect();
        for va in blas_vas {
            self.drop_guest_as(va, false);
        }
    }

    /// Shared BLAS/TLAS drop used by failed-build invalidation and released-pool cleanup.
    fn drop_guest_as(&mut self, guest_va: u64, count_order_error: bool) {
        if let Some(hash) = self.bottom_generation.remove(&guest_va)
            && let Some(old) = self.bottom.remove(&(guest_va, hash))
        {
            self.retire_as(old.structure.clone());
        }
        self.bottom_lru.remove(&guest_va);
        self.clear_blas_alias(guest_va);
        self.blas_sig.remove(&guest_va);
        self.blas_write_gens.remove(&guest_va);
        self.blas_live_sig.remove(&guest_va);
        self.blas_build_epoch.remove(&guest_va);
        if let Some(ring) = self.blas_refit_pool.remove(&guest_va) {
            for s in ring.structures.into_iter().flatten() {
                self.retire_as(s);
            }
        }
        if let Some(hash) = self.top_generation.remove(&guest_va)
            && let Some(old) = self.top.remove(&(guest_va, hash))
        {
            self.retire_as(old.structure);
        }
        if let Some(ring) = self.tlas_pool.remove(&guest_va) {
            for s in ring.structures.into_iter().flatten() {
                self.retire_as(s);
            }
        }
        self.tlas_input_fp.remove(&guest_va);
        self.tlas_blas_refs.remove(&guest_va);
        if let Some(slot) = self.tlas_slots.remove(&guest_va) {
            let idx = slot as usize;
            if idx < self.slot_to_guest.len() && self.slot_to_guest[idx] == Some(guest_va) {
                self.slot_to_guest[idx] = None;
            }
        }
        if self.latest_top.is_some_and(|(va, _)| va == guest_va) {
            self.latest_top = None;
            self.ir_as_header_rid = 0;
        }
        if count_order_error {
            self.order_errors = self.order_errors.saturating_add(1);
            HW_RT_ORDER_ERRORS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Signal + stamp + commit an AS command buffer into the frame-time / RT-queue trackers.
    /// Always attaches a lightweight completion handler so a failed RT build CB CPU-advances
    /// `build_event` instead of wedging subsequent Metal 3/4 waiters. Never waits to time work.
    fn commit_rt_command_buffer(&mut self, cb: CommandBuffer, scratch_wrap: bool) {
        let missing_event = self.build_event.is_none();
        let consumer_event = if let Some(event) = self.build_event.as_ref() {
            let next = self.build_serial.fetch_add(1, Ordering::AcqRel) + 1;
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&**event), next);
            for (buf, entries) in self.pending_compact_batches.drain(..) {
                if !entries.is_empty() {
                    self.inflight_compact_batches.push_back(CompactSizeBatch {
                        signal_val: next,
                        buf,
                        entries,
                    });
                }
            }
            next
        } else {
            self.pending_compact_batches.clear();
            0
        };
        let queue_id = self.pending_queue as u64;
        let producer_event = self.pending_producer_event;
        let blas_count = self.pending_blas_count;
        let tlas_count = self.pending_tlas_count;
        self.pending_producer_event = 0;
        self.pending_blas_count = 0;
        self.pending_tlas_count = 0;

        let fail_event = self
            .build_event
            .as_ref()
            .filter(|_| consumer_event > 0)
            .map(|ev| crate::encode_parallel::SendObj(ev.clone()));
        let traced = crate::frame_time::enabled().then(|| {
            let info = crate::frame_time::RtCommitInfo {
                queue_id,
                producer_event,
                consumer_event,
                build_serial: consumer_event,
                blas_count,
                tlas_count,
                scratch_wraps: u32::from(scratch_wrap),
                missing_event,
            };
            let started = Instant::now();
            let submission = crate::frame_time::GpuSubmission::begin_rt(started);
            let submit_id = crate::frame_time::rt_queue::begin_traced(
                crate::frame_time::rt_host_clock_ns(),
                info,
            );
            (submission, submit_id)
        });
        let done = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the completed command buffer.
            let done = unsafe { done.as_ref() };
            let err = done.error();
            let failed = err.is_some() || done.status() == MTLCommandBufferStatus::Error;
            if failed {
                if let Some(ref ev) = fail_event
                    && ev.0.signaledValue() < consumer_event
                {
                    ev.0.setSignaledValue(consumer_event);
                }
                static RT_ERR_LOGS: AtomicU64 = AtomicU64::new(0);
                let n = RT_ERR_LOGS.fetch_add(1, Ordering::Relaxed);
                if n < 20 || (n + 1).is_power_of_two() {
                    tracing::warn!(
                        consumer_event,
                        blas_count,
                        tlas_count,
                        err = ?err.as_ref().map(|e| e.localizedDescription().to_string()),
                        "bvh_metal: RT build command buffer failed; CPU-advanced build_event"
                    );
                }
            }
            if let Some((ref submission, submit_id)) = traced {
                let completion_ns = crate::frame_time::rt_host_clock_ns();
                if failed {
                    if let Some(id) = submit_id {
                        crate::frame_time::rt_queue::fail_traced(id, completion_ns);
                    }
                } else {
                    let start = done.GPUStartTime();
                    let end = done.GPUEndTime();
                    crate::frame_time::completed(
                        submission,
                        start,
                        end,
                        done.kernelStartTime(),
                        done.kernelEndTime(),
                    );
                    if let Some(id) = submit_id {
                        let start_ns = (start > 0.0).then(|| crate::frame_time::rt_host_nanos(start));
                        let end_ns = (end > 0.0).then(|| crate::frame_time::rt_host_nanos(end));
                        crate::frame_time::rt_queue::complete_traced(
                            id,
                            start_ns,
                            end_ns,
                            completion_ns,
                        );
                    }
                }
            }
        });
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };

        cb.commit();
        static SYNC_BUILD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SYNC_BUILD.get_or_init(|| {
            std::env::var("BAREMETAL_HW_RT_SYNC_BUILD").as_deref() == Ok("1")
        }) {
            cb.waitUntilCompleted();
        }
    }

    /// Commit batched live AS builds (async; no `waitUntilCompleted`).
    /// Signals [`Self::build_event`] so other `MTLCommandQueue`s can GPU-wait before tracing.
    pub fn flush_pending_builds(&mut self) {
        objc2::rc::autoreleasepool(|_| {
            // Compute → BLAS AS before ending the CB (batched sanitize + deferred BLAS ops).
            if self.pending_compute_encoder.is_some() || !self.pending_blas_ops.is_empty() {
                if let Some(q) = self
                    .pending_drain_queue
                    .clone()
                    .or_else(|| self.build_queue.clone())
                {
                    let _ = self.drain_pending_blas_ops(&q);
                } else {
                    self.end_pending_compute_encoder();
                    self.pending_blas_ops.clear();
                }
            }
            if let Some(encoder) = self.pending_encoder.take() {
                encoder.endEncoding();
            }
            self.pending_encoder_phase = None;
            let committed = if let Some(cb) = self.pending_cb.take() {
                // Only flush the specific Metal 4 queue (if any) whose `OpenBatch` still owes
                // `pre_build_event = self.pending_producer_event`. Static AS builds (producer == 0)
                // and already-committed/landed producer signals leave unrelated graphics/compute
                // `OpenBatch`es coalesced.
                let pre_val = self.pending_producer_event;
                if pre_val > 0
                    && let Some(ev) = self.pre_build_event.as_ref()
                    && ev.signaledValue() < pre_val
                {
                    if std::mem::take(&mut self.pre_build_async_pending)
                        && crate::gfx::async_encode::enabled()
                    {
                        crate::gfx::async_encode::drain();
                    }
                    if ev.signaledValue() < pre_val && crate::mtl4::has_any_open_batch() {
                        let wait = [(ev.clone(), pre_val)];
                        let _ = crate::gfx::flush_other_mtl4_open_batches_for_waits(0, &wait);
                    }
                }
                self.commit_rt_command_buffer(cb, false);
                true
            } else {
                false
            };
            self.pending_queue = 0;
            self.pending_drain_queue = None;
            self.pending_hold.clear();
            self.pending_scratch_cursor = 0;
            self.pending_scratch_gen = None;
            if committed
                && let Some(pass) = self.sanitize.as_mut()
            {
                pass.advance_ring();
            }
            let epoch = crate::metal::frame_epoch();
            if epoch != self.last_seen_frame_epoch {
                self.last_seen_frame_epoch = epoch;
                self.advance_frame();
            }
            self.drain_retired_as();
        });
    }

    /// Advance the cache's frame tick and periodically trim idle BLAS refit rings
    /// (every [`REFIT_TRIM_CADENCE`] frames) via completion-safe [`Self::retire_as`].
    pub(crate) fn advance_frame(&mut self) {
        self.frame_tick = self.frame_tick.saturating_add(1);
        if self.frame_tick % REFIT_TRIM_CADENCE == 0 {
            self.trim_idle_refit_rings();
        }
    }

    /// Release inactive historical slots in `blas_refit_pool` rings idle for `>= REFIT_IDLE_FRAMES`
    /// and drop orphaned entries absent from `bottom_generation`. Every released AS is routed
    /// through [`Self::retire_as`] so it stays alive until both AS and graphics queues complete.
    fn trim_idle_refit_rings(&mut self) -> usize {
        if self.blas_refit_pool.is_empty() {
            return 0;
        }
        let now = self.frame_tick;
        let mut to_retire: Vec<AccelerationStructure> = Vec::new();
        let mut orphan_vas: Vec<u64> = Vec::new();
        for (&va, ring) in &mut self.blas_refit_pool {
            let Some(&hash) = self.bottom_generation.get(&va) else {
                orphan_vas.push(va);
                continue;
            };
            if now.saturating_sub(ring.last_refit_frame) < REFIT_IDLE_FRAMES {
                continue;
            }
            let active_ptr = self
                .bottom
                .get(&(va, hash))
                .map(|bvh| Retained::as_ptr(&bvh.structure) as usize);
            for slot in &mut ring.structures {
                if let Some(s) = slot.as_ref()
                    && Some(Retained::as_ptr(s) as usize) != active_ptr
                    && let Some(inactive) = slot.take()
                {
                    to_retire.push(inactive);
                }
            }
            if active_ptr.is_none() {
                orphan_vas.push(va);
            }
        }
        for va in orphan_vas {
            if let Some(ring) = self.blas_refit_pool.remove(&va) {
                for s in ring.structures.into_iter().flatten() {
                    to_retire.push(s);
                }
            }
        }
        let retired = to_retire.len();
        for s in to_retire {
            self.retire_as(s);
        }
        retired
    }

    fn note_fallback(&mut self, reason: Fallback) {
        self.fallback_reason = Some(reason);
        *self.fallback_counts.entry(reason).or_default() += 1;
    }

    fn ensure_scratch(
        &mut self,
        dev: &Device,
        need: usize,
    ) -> Result<&ProtocolObject<dyn MTLBuffer>, Fallback> {
        let need = quantize_cap(need.max(1).min(MAX_SCRATCH_BYTES), SCRATCH_QUANTUM)
            .min(MAX_SCRATCH_BYTES);
        let cur = self.scratch.as_ref().map(|b| b.length()).unwrap_or(0);
        if cur < need {
            // Growing invalidates in-flight encodes that still reference the old scratch.
            self.flush_pending_builds();
            let buf = dev
                .newBufferWithLength_options(need, MTLResourceOptions::StorageModePrivate)
                .ok_or(Fallback::MetalBuildFailed)?;
            self.scratch = Some(buf);
            self.scratch_generation = self.scratch_generation.wrapping_add(1);
        }
        Ok(self.scratch.as_ref().expect("scratch just ensured"))
    }

    /// Per-job scratch slice for an open/new pending AS batch (`RT_SCRATCH_PER_JOB`).
    fn allocate_scratch_slice(
        &mut self,
        queue: &CommandQueue,
        needed: usize,
    ) -> Result<(SharedBuffer, usize), Fallback> {
        let needed = needed.max(1);
        let aligned = needed.div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN;
        let (mut offset, mut next_cursor) =
            plan_scratch_offset(self.pending_scratch_cursor, needed, SCRATCH_PER_JOB_CAP);
        let have = self.scratch.as_ref().map(|b| b.length()).unwrap_or(0);
        let need_len = offset.saturating_add(needed);
        if have < need_len {
            let target_len = (offset + needed)
                .max(16 * 1024 * 1024)
                .min(SCRATCH_PER_JOB_CAP)
                .max(needed)
                .min(MAX_SCRATCH_BYTES);
            if let Some(old) = self.scratch.take() {
                // SAFETY: MTLBuffer is an NSObject subclass; keep old scratch alive for in-CB encodes.
                let hold: Retained<AnyObject> = unsafe { Retained::cast_unchecked(old) };
                self.pending_hold.push(hold);
            }
            let serial = self.build_serial.load(Ordering::Acquire);
            let dev = queue.device();
            let buf = dev
                .newBufferWithLength_options(target_len, MTLResourceOptions::StorageModePrivate)
                .ok_or(Fallback::MetalBuildFailed)?;
            self.scratch = Some(buf);
            self.scratch_generation = self.scratch_generation.wrapping_add(1);
            // New scratch vs prior CB: wait on last build_event before opening the AS encoder.
            // Skip when the event already reached `serial` (redundant GPU wait / sync bubble).
            if self.pending_encoder.is_none()
                && serial > 0
                && self.pending_scratch_gen != Some(self.scratch_generation)
            {
                if let Some(ev) = self.build_event.clone() {
                    if ev.signaledValue() < serial {
                        let cb = self.pending_cb_for(queue)?;
                        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), serial);
                    }
                }
            }
            offset = 0;
            next_cursor = aligned.min(SCRATCH_PER_JOB_CAP);
        }
        let scratch = self
            .scratch
            .as_ref()
            .ok_or(Fallback::MetalBuildFailed)?
            .clone();
        self.pending_scratch_cursor = next_cursor;
        self.pending_scratch_gen = Some(self.scratch_generation);
        Ok((scratch, offset))
    }

    /// Drop TLAS cache / ring entries for guest VAs that no longer own a VRT1 slot (or latest).
    fn prune_stale_tlas(&mut self) {
        let mut keep: HashMap<u64, ()> = HashMap::default();
        for slot in 1..=TOP_SLOTS {
            if let Some(va) = self.slot_to_guest[slot] {
                keep.insert(va, ());
            }
        }
        if let Some((va, _)) = self.latest_top {
            keep.insert(va, ());
        }
        if keep.is_empty() {
            return;
        }
        let stale: Vec<(u64, u64)> = self
            .top_generation
            .iter()
            .filter(|(va, _)| !keep.contains_key(va))
            .map(|(&va, &hash)| (va, hash))
            .collect();
        for (va, hash) in stale {
            self.top_generation.remove(&va);
            if let Some(old) = self.top.remove(&(va, hash)) {
                self.retire_as(old.structure);
            }
            if let Some(ring) = self.tlas_pool.remove(&va) {
                for s in ring.structures.into_iter().flatten() {
                    self.retire_as(s);
                }
            }
            self.tlas_slots.remove(&va);
            self.tlas_input_fp.remove(&va);
            self.tlas_blas_refs.remove(&va);
        }
        let drop_pool_vas: Vec<u64> = self
            .tlas_pool
            .keys()
            .copied()
            .filter(|va| !keep.contains_key(va))
            .collect();
        for va in drop_pool_vas {
            if let Some(ring) = self.tlas_pool.remove(&va) {
                for s in ring.structures.into_iter().flatten() {
                    self.retire_as(s);
                }
            }
        }
        let drop_top_keys: Vec<(u64, u64)> = self
            .top
            .keys()
            .copied()
            .filter(|(va, _)| !keep.contains_key(va))
            .collect();
        for key in drop_top_keys {
            if let Some(old) = self.top.remove(&key) {
                self.retire_as(old.structure);
            }
        }
        self.tlas_blas_refs.retain(|va, _| keep.contains_key(va));
        self.tlas_input_fp.retain(|va, _| keep.contains_key(va));
    }

    fn end_pending_as_encoder(&mut self) {
        if let Some(encoder) = self.pending_encoder.take() {
            encoder.endEncoding();
        }
        self.pending_encoder_phase = None;
    }

    fn end_pending_compute_encoder(&mut self) {
        if let Some(encoder) = self.pending_compute_encoder.take() {
            encoder.endEncoding();
        }
    }

    /// End open sanitize compute (once), then drain queued BLAS ops into one Blas AS encoder.
    fn drain_pending_blas_ops(&mut self, queue: &CommandQueue) -> Result<(), Fallback> {
        self.end_pending_compute_encoder();
        if self.pending_blas_ops.is_empty() {
            return Ok(());
        }
        let ops = std::mem::take(&mut self.pending_blas_ops);
        for op in ops {
            self.encode_pending_blas_op(queue, op)?;
        }
        Ok(())
    }

    /// Mid-drain scratch wrap: commit BLAS-so-far without dropping holds or advancing sanitize ring.
    fn commit_pending_cb_for_scratch_wrap(&mut self) {
        self.end_pending_as_encoder();
        if let Some(cb) = self.pending_cb.take() {
            self.commit_rt_command_buffer(cb, true);
        }
        self.pending_queue = 0;
        self.pending_scratch_cursor = 0;
        self.pending_scratch_gen = None;
        // Keep pending_hold + pending_drain_queue: remaining BLAS ops still need them.
    }

    fn encode_pending_blas_op(
        &mut self,
        queue: &CommandQueue,
        op: PendingBlasOp,
    ) -> Result<(), Fallback> {
        if let PendingBlasOp::WriteCompactedSize {
            structure,
            buf,
            offset,
        } = op
        {
            self.begin_as_encoder_phase(AsEncoderPhase::Blas);
            let encoder = self.pending_encoder_for(queue)?;
            encoder.writeCompactedAccelerationStructureSize_toBuffer_offset(
                &structure, &buf, offset,
            );
            return Ok(());
        }
        let dev = queue.device();
        let scratch_len = match &op {
            PendingBlasOp::Build { scratch_len, .. } | PendingBlasOp::Refit { scratch_len, .. } => {
                *scratch_len
            }
            PendingBlasOp::WriteCompactedSize { .. } => unreachable!(),
        };
        if rt_scratch_per_job_enabled() {
            let (offset, _) =
                plan_scratch_offset(self.pending_scratch_cursor, scratch_len, SCRATCH_PER_JOB_CAP);
            if offset == 0 && self.pending_scratch_cursor > 0 && self.pending_encoder.is_some() {
                self.commit_pending_cb_for_scratch_wrap();
            }
        }
        let (scratch, offset) = if rt_scratch_per_job_enabled() {
            self.allocate_scratch_slice(queue, scratch_len)?
        } else {
            self.ensure_scratch(&dev, scratch_len)?;
            (self.scratch.as_ref().expect("scratch ensured").clone(), 0)
        };
        self.begin_as_encoder_phase(AsEncoderPhase::Blas);
        {
            let encoder = self.pending_encoder_for(queue)?;
            match op {
                PendingBlasOp::Build { structure, desc, .. } => {
                    encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        &structure, &desc, &scratch, offset,
                    );
                }
                PendingBlasOp::Refit {
                    source,
                    dest,
                    desc,
                    ..
                } => {
                    // SAFETY: source previously built with Refit; dest sized >= accelerationStructureSize.
                    unsafe {
                        encoder.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                            &source,
                            &desc,
                            Some(&dest),
                            Some(&scratch),
                            offset,
                        );
                    }
                }
                PendingBlasOp::WriteCompactedSize { .. } => unreachable!(),
            }
        }
        self.pending_blas_count = self.pending_blas_count.saturating_add(1);
        Ok(())
    }

    fn queue_pending_blas_build(
        &mut self,
        queue: &CommandQueue,
        structure: &ProtocolObject<dyn MTLAccelerationStructure>,
        desc: &MTLAccelerationStructureDescriptor,
        hold: Retained<AnyObject>,
        scratch_len: usize,
    ) {
        if self.pending_drain_queue.is_none() {
            self.pending_drain_queue = Some(queue.retain());
        }
        self.pending_blas_ops.push(PendingBlasOp::Build {
            structure: structure.retain(),
            desc: desc.retain(),
            scratch_len,
        });
        self.pending_hold.push(hold);
    }

    fn queue_pending_blas_refit(
        &mut self,
        queue: &CommandQueue,
        source: &ProtocolObject<dyn MTLAccelerationStructure>,
        dest: &ProtocolObject<dyn MTLAccelerationStructure>,
        desc: &MTLAccelerationStructureDescriptor,
        hold: Retained<AnyObject>,
        scratch_len: usize,
    ) {
        if self.pending_drain_queue.is_none() {
            self.pending_drain_queue = Some(queue.retain());
        }
        self.pending_blas_ops.push(PendingBlasOp::Refit {
            source: source.retain(),
            dest: dest.retain(),
            desc: desc.retain(),
            scratch_len,
        });
        self.pending_hold.push(hold);
    }

    /// Reuse (or open) the pending sanitize compute encoder on `pending_cb`.
    fn pending_compute_encoder_for(
        &mut self,
        queue: &CommandQueue,
    ) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>, Fallback> {
        self.end_pending_as_encoder();
        let _ = self.pending_cb_for(queue)?;
        if self.pending_compute_encoder.is_none() {
            let encoder = self
                .pending_cb
                .as_ref()
                .expect("CB open")
                .computeCommandEncoder()
                .ok_or(Fallback::MetalBuildFailed)?;
            self.pending_compute_encoder = Some(encoder);
            if self.pending_drain_queue.is_none() {
                self.pending_drain_queue = Some(queue.retain());
            }
        }
        Ok(self
            .pending_compute_encoder
            .as_ref()
            .expect("pending compute encoder just opened"))
    }

    /// Split on Blas↔Tlas; reuse encoder for same phase. Returns whether a split occurred.
    fn begin_as_encoder_phase(&mut self, phase: AsEncoderPhase) -> bool {
        let split = self.pending_encoder_phase.is_some_and(|p| p != phase);
        if split {
            self.end_pending_as_encoder();
        }
        self.pending_encoder_phase = Some(phase);
        split
    }

    fn pending_cb_for(
        &mut self,
        queue: &CommandQueue,
    ) -> Result<&CommandBuffer, Fallback> {
        let q = queue as *const CommandQueue as usize;
        if self.pending_cb.is_some() && self.pending_queue != q {
            self.flush_pending_builds();
        }
        if self.pending_cb.is_none() {
            let cb = queue.commandBuffer().ok_or(Fallback::MetalBuildFailed)?;
            self.pending_producer_event = 0;
            if self.pending_pre_wait > 0
                && let Some(ev) = self.pre_build_event.as_ref()
            {
                let val = std::mem::take(&mut self.pending_pre_wait);
                if val > self.max_build_queue_pre_wait && ev.signaledValue() < val {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&**ev), val);
                    self.pending_producer_event = val;
                    self.max_build_queue_pre_wait = val;
                }
            }
            self.pending_cb = Some(cb);
            self.pending_queue = q;
            self.pending_blas_count = 0;
            self.pending_tlas_count = 0;
        }
        Ok(self.pending_cb.as_ref().expect("pending CB just opened"))
    }

    fn pending_encoder_for(
        &mut self,
        queue: &CommandQueue,
    ) -> Result<&ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>, Fallback> {
        // One encoder at a time: compute must already be ended (via drain_pending_blas_ops).
        debug_assert!(
            self.pending_compute_encoder.is_none(),
            "AS encoder opened while sanitize compute still open"
        );
        let _ = self.pending_cb_for(queue)?;
        if self.pending_encoder.is_none() {
            let encoder = self
                .pending_cb
                .as_ref()
                .expect("CB open")
                .accelerationStructureCommandEncoder()
                .ok_or(Fallback::MetalBuildFailed)?;
            self.pending_encoder = Some(encoder);
        }
        Ok(self
            .pending_encoder
            .as_ref()
            .expect("pending encoder just opened"))
    }

    fn ensure_sanitize(&mut self, dev: &Device) -> Option<&mut SanitizePass> {
        if !self.sanitize_init {
            self.sanitize_init = true;
            if sanitize::mode() != SanitizeMode::Off {
                self.sanitize = SanitizePass::try_new(dev);
                if self.sanitize.is_none() {
                    tracing::warn!("hw_rt: BAREMETAL_RT_GPU_SANITIZE kernels unavailable; off");
                }
            }
        }
        self.sanitize.as_mut()
    }

    /// Fast static BLAS dedup check before CPU geometry decode.
    pub fn blas_matches_static(&mut self, guest_va: u64, geom_sig: u64) -> bool {
        if self.blas_sig.get(&guest_va) == Some(&geom_sig)
            && let Some(&live_hash) = self.bottom_generation.get(&guest_va)
            && self.bottom.contains_key(&(guest_va, live_hash))
        {
            self.deduped += 1;
            self.cached += 1;
            self.touch_blas(guest_va);
            return true;
        }
        false
    }

    #[inline]
    fn next_decoded_tick(&self) -> u64 {
        let t = self.decoded_upload_tick.get().wrapping_add(1);
        self.decoded_upload_tick.set(t);
        t
    }

    /// Look up cached Xbox-decoded Float3 vertices (+ optional u16 indices) with exact element counts.
    pub fn get_decoded_upload(
        &self,
        sig: u64,
    ) -> Option<(SharedBuffer, u32, Option<SharedBuffer>, u32)> {
        let (v, i, last) = self.decoded_uploads.get(&sig)?;
        last.set(self.next_decoded_tick());
        let vc = (v.length() / 12) as u32;
        let ic = i.as_ref().map(|b| (b.length() / 2) as u32).unwrap_or(0);
        Some((v.clone(), vc, i.clone(), ic))
    }

    /// Look up cached decoded meshlet u16 indices with `(ibuf, index_count, used_vertices)`.
    pub fn get_decoded_index_upload(&self, sig: u64) -> Option<(SharedBuffer, u32, u32)> {
        let (i, used, last) = self.decoded_index_uploads.get(&sig)?;
        last.set(self.next_decoded_tick());
        Some((i.clone(), (i.length() / 2) as u32, *used))
    }

    /// Whether `buf` is one of our already-finite CPU-decoded format-16 vertex buffers.
    fn is_decoded_vertex_buf(&self, buf: &ProtocolObject<dyn MTLBuffer>) -> bool {
        let ptr = std::ptr::from_ref(buf) as *const () as usize;
        self.decoded_vertex_ptrs.contains(&ptr)
    }

    /// Whether `buf` is a CPU-decoded index upload (paired or meshlet-only).
    fn is_decoded_index_buf(&self, buf: &ProtocolObject<dyn MTLBuffer>) -> bool {
        let ptr = std::ptr::from_ref(buf) as *const () as usize;
        self.decoded_index_ptrs.contains(&ptr)
    }

    fn rebuild_decoded_ptr_sets(&mut self) {
        self.decoded_vertex_ptrs.clear();
        self.decoded_index_ptrs.clear();
        for (vbuf, ibuf, _) in self.decoded_uploads.values() {
            let vptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(vbuf.as_ref())
                as *const () as usize;
            self.decoded_vertex_ptrs.insert(vptr);
            if let Some(i) = ibuf {
                let iptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(i.as_ref())
                    as *const () as usize;
                self.decoded_index_ptrs.insert(iptr);
            }
        }
        for (ibuf, _, _) in self.decoded_index_uploads.values() {
            let iptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(ibuf.as_ref())
                as *const () as usize;
            self.decoded_index_ptrs.insert(iptr);
        }
    }

    fn evict_cold_decoded_uploads(&mut self, max_count: usize, max_bytes: usize) {
        if self.decoded_uploads.len() < max_count && self.decoded_uploads_bytes < max_bytes {
            return;
        }
        let n = self.decoded_uploads.len();
        if n == 0 {
            return;
        }
        let mut order: Vec<(u64, u64, usize)> = self
            .decoded_uploads
            .iter()
            .map(|(&sig, (v, i, tick))| {
                let sz = v.length() + i.as_ref().map_or(0, |b| b.length());
                (tick.get(), sig, sz)
            })
            .collect();
        let min_drop = (n / 4).max(1);
        let target_bytes = (max_bytes / 4).saturating_mul(3);
        if min_drop < n {
            order.select_nth_unstable_by_key(min_drop, |&(t, _, _)| t);
        }
        let mut dropped = 0usize;
        for &(_, sig, sz) in &order[..min_drop.min(n)] {
            if self.decoded_uploads.remove(&sig).is_some() {
                self.decoded_uploads_bytes = self.decoded_uploads_bytes.saturating_sub(sz);
                dropped += 1;
            }
        }
        if self.decoded_uploads_bytes > target_bytes && dropped < n {
            let rest = &mut order[min_drop.min(n)..];
            rest.sort_unstable_by_key(|&(t, _, _)| t);
            for &(_, sig, sz) in rest.iter() {
                if self.decoded_uploads_bytes <= target_bytes {
                    break;
                }
                if self.decoded_uploads.remove(&sig).is_some() {
                    self.decoded_uploads_bytes = self.decoded_uploads_bytes.saturating_sub(sz);
                }
            }
        }
        self.rebuild_decoded_ptr_sets();
    }

    fn evict_cold_decoded_index_uploads(&mut self, max_count: usize, max_bytes: usize) {
        if self.decoded_index_uploads.len() < max_count && self.decoded_index_bytes < max_bytes {
            return;
        }
        let n = self.decoded_index_uploads.len();
        if n == 0 {
            return;
        }
        let mut order: Vec<(u64, u64, usize)> = self
            .decoded_index_uploads
            .iter()
            .map(|(&sig, (i, _, tick))| (tick.get(), sig, i.length()))
            .collect();
        let min_drop = (n / 4).max(1);
        let target_bytes = (max_bytes / 4).saturating_mul(3);
        if min_drop < n {
            order.select_nth_unstable_by_key(min_drop, |&(t, _, _)| t);
        }
        let mut dropped = 0usize;
        for &(_, sig, sz) in &order[..min_drop.min(n)] {
            if self.decoded_index_uploads.remove(&sig).is_some() {
                self.decoded_index_bytes = self.decoded_index_bytes.saturating_sub(sz);
                dropped += 1;
            }
        }
        if self.decoded_index_bytes > target_bytes && dropped < n {
            let rest = &mut order[min_drop.min(n)..];
            rest.sort_unstable_by_key(|&(t, _, _)| t);
            for &(_, sig, sz) in rest.iter() {
                if self.decoded_index_bytes <= target_bytes {
                    break;
                }
                if self.decoded_index_uploads.remove(&sig).is_some() {
                    self.decoded_index_bytes = self.decoded_index_bytes.saturating_sub(sz);
                }
            }
        }
        self.rebuild_decoded_ptr_sets();
    }

    /// Upload Xbox-decoded Float3 vertices (+ optional u16 indices); cached by `sig` with LRU eviction.
    pub fn ensure_decoded_upload(
        &mut self,
        dev: &Device,
        sig: u64,
        vertices: &[u8],
        indices: Option<&[u8]>,
    ) -> Result<(SharedBuffer, Option<SharedBuffer>), Fallback> {
        if let Some((v, i, last)) = self.decoded_uploads.get(&sig) {
            last.set(self.next_decoded_tick());
            return Ok((v.clone(), i.clone()));
        }
        if vertices.is_empty() {
            return Err(Fallback::Empty);
        }
        self.evict_cold_decoded_uploads(MAX_DECODED_UPLOADS, MAX_DECODED_UPLOAD_BYTES);
        let vbuf = upload_bytes(dev, vertices)?;
        let ibuf = match indices {
            Some(i) if !i.is_empty() => Some(upload_bytes(dev, i)?),
            _ => None,
        };
        let vptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(vbuf.as_ref()) as *const () as usize;
        self.decoded_vertex_ptrs.insert(vptr);
        if let Some(ref i) = ibuf {
            let iptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(i.as_ref()) as *const () as usize;
            self.decoded_index_ptrs.insert(iptr);
        }
        let added_bytes = vbuf.length() + ibuf.as_ref().map_or(0, |b| b.length());
        self.decoded_uploads_bytes = self.decoded_uploads_bytes.saturating_add(added_bytes);
        let tick = self.next_decoded_tick();
        self.decoded_uploads
            .insert(sig, (vbuf.clone(), ibuf.clone(), Cell::new(tick)));
        Ok((vbuf, ibuf))
    }

    /// Upload decoded meshlet u16 indices only (recording `used` = `max_idx + 1`); cached by `sig` with LRU eviction.
    pub fn ensure_decoded_index_upload(
        &mut self,
        dev: &Device,
        sig: u64,
        indices: &[u8],
        used: u32,
    ) -> Result<SharedBuffer, Fallback> {
        if let Some((hit, _, last)) = self.decoded_index_uploads.get(&sig) {
            last.set(self.next_decoded_tick());
            return Ok(hit.clone());
        }
        if indices.is_empty() {
            return Err(Fallback::Empty);
        }
        self.evict_cold_decoded_index_uploads(MAX_DECODED_INDEX_UPLOADS, MAX_DECODED_INDEX_BYTES);
        let ibuf = upload_bytes(dev, indices)?;
        let iptr = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(ibuf.as_ref()) as *const () as usize;
        self.decoded_index_ptrs.insert(iptr);
        self.decoded_index_bytes = self.decoded_index_bytes.saturating_add(ibuf.length());
        let tick = self.next_decoded_tick();
        self.decoded_index_uploads
            .insert(sig, (ibuf.clone(), used, Cell::new(tick)));
        Ok(ibuf)
    }

    fn encode_build(
        &mut self,
        queue: &CommandQueue,
        structure: &ProtocolObject<dyn MTLAccelerationStructure>,
        desc: &MTLAccelerationStructureDescriptor,
        hold: Retained<AnyObject>,
        phase: AsEncoderPhase,
        scratch_len: Option<usize>,
    ) -> Result<(), Fallback> {
        let scratch_len = scratch_len.unwrap_or_else(|| {
            let sizes = queue.device().accelerationStructureSizesWithDescriptor(desc);
            sizes.buildScratchBufferSize.max(1)
        });
        // Batch with open sanitize compute: defer BLAS into pending_blas_ops (one AS encoder later).
        if phase == AsEncoderPhase::Blas && self.pending_compute_encoder.is_some() {
            self.queue_pending_blas_build(queue, structure, desc, hold, scratch_len);
            return Ok(());
        }
        // TLAS (or leftover queued BLAS) must run after Compute → BLAS drain.
        if phase == AsEncoderPhase::Tlas
            || self.pending_compute_encoder.is_some()
            || !self.pending_blas_ops.is_empty()
        {
            self.drain_pending_blas_ops(queue)?;
        }
        let (scratch, offset) = if rt_scratch_per_job_enabled() {
            self.allocate_scratch_slice(queue, scratch_len)?
        } else {
            self.ensure_scratch(&queue.device(), scratch_len)?;
            (self.scratch.as_ref().expect("scratch ensured").clone(), 0)
        };
        self.begin_as_encoder_phase(phase);
        {
            let encoder = self.pending_encoder_for(queue)?;
            encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                structure, desc, &scratch, offset,
            );
        }
        match phase {
            AsEncoderPhase::Blas => {
                self.pending_blas_count = self.pending_blas_count.saturating_add(1);
            }
            AsEncoderPhase::Tlas => {
                self.pending_tlas_count = self.pending_tlas_count.saturating_add(1);
            }
        }
        self.pending_hold.push(hold);
        Ok(())
    }

    /// Encode a zero-stall compacted-size query for a freshly built static BLAS into the open AS
    /// encoder. The size is read back asynchronously once `build_event` reaches the CB's serial.
    fn enqueue_compact_size_query(
        &mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        structure: &AccelerationStructure,
    ) {
        if !blas_compact_enabled() || self.build_event.is_none() {
            return;
        }
        let orig_size = structure.size();
        if orig_size < BLAS_COMPACT_MIN_BYTES {
            return;
        }
        let need_new = self
            .pending_compact_batches
            .last()
            .is_none_or(|(_, entries)| entries.len() >= BLAS_COMPACT_SLOTS_PER_BUF);
        if need_new {
            let dev = queue.device();
            let Some(buf) = dev.newBufferWithLength_options(
                BLAS_COMPACT_SLOTS_PER_BUF * std::mem::size_of::<u32>(),
                MTLResourceOptions::StorageModeShared,
            ) else {
                return;
            };
            self.pending_compact_batches.push((buf, Vec::new()));
        }
        let (buf, slot) = {
            let (buf, entries) = self
                .pending_compact_batches
                .last_mut()
                .expect("batch ensured");
            let slot = entries.len();
            entries.push(PendingCompactSize {
                guest_va,
                content_hash,
                structure: structure.clone(),
                orig_size,
                slot,
            });
            (buf.clone(), slot)
        };
        let offset = slot * std::mem::size_of::<u32>();
        // Keep sanitize compute encoder open across bursts of static BLAS builds: queue the
        // compacted-size query right behind its deferred Build op in `pending_blas_ops`.
        if self.pending_compute_encoder.is_some() || !self.pending_blas_ops.is_empty() {
            if self.pending_drain_queue.is_none() {
                self.pending_drain_queue = Some(queue.retain());
            }
            self.pending_blas_ops.push(PendingBlasOp::WriteCompactedSize {
                structure: structure.clone(),
                buf,
                offset,
            });
            return;
        }
        self.begin_as_encoder_phase(AsEncoderPhase::Blas);
        if let Ok(encoder) = self.pending_encoder_for(queue) {
            encoder.writeCompactedAccelerationStructureSize_toBuffer_offset(
                structure,
                &buf,
                offset,
            );
        }
    }

    /// Two-phase async static BLAS compaction (srt54558 #153): reads GPU-completed compacted sizes
    /// without stalling CPU and encodes a bounded budget of `copyAndCompactAccelerationStructure`
    /// onto `build_queue` ahead of the frame's TLAS builds (throttled by both byte budget and
    /// BLAS count so world-load bursts never hitch frames).
    pub fn drain_ready_compactions(&mut self, queue: &CommandQueue) {
        if !blas_compact_enabled()
            || (self.inflight_compact_batches.is_empty() && self.ready_compact_entries.is_empty())
        {
            return;
        }
        let done = self
            .build_event
            .as_ref()
            .map(|e| e.signaledValue())
            .unwrap_or(0);
        while self
            .inflight_compact_batches
            .front()
            .is_some_and(|b| b.signal_val <= done)
        {
            let batch = self
                .inflight_compact_batches
                .pop_front()
                .expect("checked front");
            let base = batch.buf.contents().as_ptr().cast::<u32>();
            for entry in batch.entries {
                // SAFETY: `batch.buf` holds `BLAS_COMPACT_SLOTS_PER_BUF` `u32` slots and
                // `build_event >= signal_val` guarantees GPU writes are complete and visible.
                let compact_size = unsafe { *base.add(entry.slot) } as usize;
                if compact_size > 0 && compact_size + BLAS_COMPACT_MIN_SAVINGS <= entry.orig_size {
                    self.ready_compact_entries.push_back((
                        entry.guest_va,
                        entry.content_hash,
                        entry.structure,
                        entry.orig_size,
                        compact_size,
                    ));
                }
            }
        }
        if self.ready_compact_entries.is_empty() {
            return;
        }
        let dev = queue.device();
        let max_bytes = blas_compact_budget_per_drain();
        let max_count = blas_compact_max_count_per_drain();
        let mut budget_used = 0usize;
        let mut drained_count = 0usize;
        let prev_compacted = self.compacted;
        let mut compacted_roots: HashMap<u64, (u64, Rc<MetalBvh>)> = HashMap::default();
        while let Some((guest_va, content_hash, src, orig_size, compact_size)) =
            self.ready_compact_entries.front().cloned()
        {
            if should_stop_compact_drain(
                drained_count,
                budget_used,
                compact_size,
                max_count,
                max_bytes,
            ) {
                break;
            }
            self.ready_compact_entries.pop_front();
            let Some((bounds, root)) = self.bottom.get(&(guest_va, content_hash)).and_then(|cur| {
                (!cur.refittable
                    && std::ptr::eq(Retained::as_ptr(&cur.structure), Retained::as_ptr(&src)))
                .then_some((cur.bounds, cur.root))
            }) else {
                continue;
            };
            let Some(dst) = dev.newAccelerationStructureWithSize(compact_size) else {
                break;
            };
            // Compact reads BLAS size; flush batched sanitize→BLAS before encoding compact.
            if self.drain_pending_blas_ops(queue).is_err() {
                break;
            }
            self.begin_as_encoder_phase(AsEncoderPhase::Blas);
            let Ok(encoder) = self.pending_encoder_for(queue) else {
                break;
            };
            encoder.copyAndCompactAccelerationStructure_toAccelerationStructure(&src, &dst);
            self.retire_as(src);
            let compacted_bvh = Rc::new(MetalBvh {
                structure: dst,
                primitive_nodes: Vec::new(),
                bounds,
                root,
                refittable: false,
            });
            self.bottom
                .insert((guest_va, content_hash), compacted_bvh.clone());
            compacted_roots.insert(guest_va, (content_hash, compacted_bvh));
            budget_used = budget_used.saturating_add(compact_size);
            drained_count += 1;
            self.compacted += 1;
            self.compacted_saved_bytes = self
                .compacted_saved_bytes
                .saturating_add((orig_size - compact_size) as u64);
        }
        // Keep compact/copy aliases pointing at their compacted roots in a single O(|blas_alias|) pass.
        if !compacted_roots.is_empty() && !self.blas_alias.is_empty() {
            let updates: Vec<(u64, u64, Rc<MetalBvh>)> = self
                .blas_alias
                .iter()
                .filter_map(|(&dst_va, &root_va)| {
                    let (hash, bvh) = compacted_roots.get(&root_va)?;
                    (self.bottom_generation.get(&dst_va) == Some(hash))
                        .then(|| (dst_va, *hash, bvh.clone()))
                })
                .collect();
            for (alias_va, hash, bvh) in updates {
                self.bottom.insert((alias_va, hash), bvh);
            }
        }
        if self.compacted > prev_compacted && (prev_compacted / 512 != self.compacted / 512 || prev_compacted == 0) {
            tracing::info!(
                compacted = self.compacted,
                saved_mb = self.compacted_saved_bytes / (1024 * 1024),
                queued = self.ready_compact_entries.len(),
                "hw_rt: static BLAS compaction progress"
            );
        }
    }

    fn encode_refit(
        &mut self,
        queue: &CommandQueue,
        source: &ProtocolObject<dyn MTLAccelerationStructure>,
        dest: &ProtocolObject<dyn MTLAccelerationStructure>,
        desc: &MTLAccelerationStructureDescriptor,
        hold: Retained<AnyObject>,
        phase: AsEncoderPhase,
        scratch_len: Option<usize>,
    ) -> Result<(), Fallback> {
        let scratch_len = scratch_len.unwrap_or_else(|| {
            let sizes = queue.device().accelerationStructureSizesWithDescriptor(desc);
            sizes.refitScratchBufferSize.max(1)
        });
        if phase == AsEncoderPhase::Blas && self.pending_compute_encoder.is_some() {
            self.queue_pending_blas_refit(queue, source, dest, desc, hold, scratch_len);
            return Ok(());
        }
        if phase == AsEncoderPhase::Tlas
            || self.pending_compute_encoder.is_some()
            || !self.pending_blas_ops.is_empty()
        {
            self.drain_pending_blas_ops(queue)?;
        }
        let (scratch, offset) = if rt_scratch_per_job_enabled() {
            self.allocate_scratch_slice(queue, scratch_len)?
        } else {
            self.ensure_scratch(&queue.device(), scratch_len)?;
            (self.scratch.as_ref().expect("scratch ensured").clone(), 0)
        };
        self.begin_as_encoder_phase(phase);
        {
            let encoder = self.pending_encoder_for(queue)?;
            // SAFETY: source previously built with Refit; dest sized >= accelerationStructureSize;
            // scratch sized from Metal query (or caller-supplied cache).
            unsafe {
                encoder.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                    source,
                    desc,
                    Some(dest),
                    Some(&scratch),
                    offset,
                );
            }
        }
        match phase {
            AsEncoderPhase::Blas => {
                self.pending_blas_count = self.pending_blas_count.saturating_add(1);
            }
            AsEncoderPhase::Tlas => {
                self.pending_tlas_count = self.pending_tlas_count.saturating_add(1);
            }
        }
        self.pending_hold.push(hold);
        Ok(())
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
        if let Some(old) = self.bottom_generation.insert(guest_va, content_hash)
            && old != content_hash
        {
            self.bottom.remove(&(guest_va, old));
        }
        // Fresh build at this VA: it is a root, not an alias of something else.
        self.clear_blas_alias(guest_va);
        self.built += 1;
        self.bottom.insert(key, Rc::new(bvh));
        self.touch_blas(guest_va);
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
            && let Some(old_tlas) = self.top.remove(&(guest_va, old))
        {
            self.retire_as(old_tlas.structure);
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
        let aliases = &self.blas_alias;
        let tlas = match builder.build_top(bytes, |address| {
            let root = resolve_blas_alias_root(aliases, address);
            let hash = blas_hash(address).or_else(|| blas_hash(root))?;
            bottoms
                .get(&(address, hash))
                .or_else(|| bottoms.get(&(root, hash)))
                .map(|r| r.as_ref())
        }) {
            Ok(tlas) => tlas,
            Err(reason) => {
                self.note_fallback(reason);
                return Err(reason);
            }
        };
        self.built += 1;
        let instances = tlas.instance_nodes.len() as u64;
        self.top.insert(key, tlas);
        self.consider_latest_tlas(key, instances);
        self.maybe_log(mode);
        Ok(self.top.get(&key).expect("just inserted"))
    }

    /// Latest built TLAS, or a once-built empty 0-instance TLAS (never a null resource ID).
    pub fn tlas_for_bind<'a>(
        &'a mut self,
        queue: &CommandQueue,
    ) -> Result<&'a MetalTlas, Fallback> {
        // Flush before any shader bind so the TLAS build CB precedes readers on this queue.
        self.flush_pending_builds();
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

    /// Remember a built TLAS; `USER_HW_RT_TLAS` keeps the highest instance-count TLAS.
    pub fn set_latest_tlas(&mut self, guest_va: u64, content_hash: u64, tlas: MetalTlas) {
        let key = (guest_va, content_hash);
        let instances = tlas.instance_nodes.len() as u64;
        let rid = resource_id_public(tlas.structure.gpuResourceID());
        if let Some(old) = self.top_generation.insert(guest_va, content_hash)
            && old != content_hash
            && let Some(old_tlas) = self.top.remove(&(guest_va, old))
        {
            self.retire_as(old_tlas.structure);
        }
        self.top.insert(key, tlas);
        // Each title TLAS needs its own VRT1 stub / IR header slot (shadow ≠ GI).
        let _ = self.assign_tlas_slot(guest_va, rid);
        self.consider_latest_tlas(key, instances);
        // Slot steal can orphan prior guest VAs — drop their pooled AS / top entries.
        if self.top_generation.len() > VRT1_HEADER_COUNT {
            self.prune_stale_tlas();
        }
    }

    /// Prefer the largest TLAS so a 1-instance shadow TLAS cannot displace the world TLAS.
    fn consider_latest_tlas(&mut self, key: (u64, u64), instances: u64) {
        self.tlas_max_instances = self.tlas_max_instances.max(instances);
        let replace = match self.latest_top {
            None => true,
            Some(prev) if prev == key => true,
            Some(prev) => {
                let prev_n = self
                    .top
                    .get(&prev)
                    .map(|t| t.instance_nodes.len() as u64)
                    .unwrap_or(0);
                instances >= prev_n
            }
        };
        if replace {
            self.latest_top = Some(key);
            // Header rid is refreshed on the next bind (needs the Metal device).
            self.ir_as_header_rid = 0;
        }
    }

    /// Ensure the IR AS header buffer exists and names `resource_id`.
    pub(crate) fn ensure_ir_as_header(
        &mut self,
        dev: &Device,
        resource_id: u64,
    ) -> Option<&SharedBuffer> {
        if self.ir_as_header.is_none() {
            let buf = dev
                .newBufferWithLength_options(
                    IR_AS_BUFFER_BYTES,
                    MTLResourceOptions::StorageModeShared,
                )?;
            // Zeroed: header + contribution[] start empty until written below.
            self.ir_as_header = Some(buf);
            self.ir_as_header_rid = 0;
        }
        let buf = self.ir_as_header.as_ref()?;
        if self.ir_as_header_rid != resource_id {
            let contrib_va = buf.gpuAddress() + IR_AS_HEADER_BYTES as u64;
            let header = ir_as_slot_header(resource_id, contrib_va);
            // SAFETY: shared buffer, CPU-writable; GPU reads only after encode patches it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    header.as_ptr(),
                    buf.contents().as_ptr().cast::<u8>(),
                    IR_AS_HEADER_BYTES,
                );
            }
            self.ir_as_header_rid = resource_id;
        }
        self.ir_as_header.as_ref()
    }

    /// Allocate the nine-slot VRT1 IR header table (slot 0 = empty TLAS). Idempotent.
    pub fn ensure_vrt1_slot_table(&mut self, queue: &CommandQueue) -> Result<(), Fallback> {
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            return Err(Fallback::UnsupportedDevice);
        }
        if self.vrt1_headers.is_none() {
            let buf = dev
                .newBufferWithLength_options(
                    VRT1_BUFFER_BYTES,
                    MTLResourceOptions::StorageModeShared,
                )
                .ok_or(Fallback::MetalBuildFailed)?;
            self.vrt1_headers = Some(buf);
            self.vrt1_rids = [0; VRT1_HEADER_COUNT];
            self.vrt1_ring_rids = [[0; VRT1_HEADER_COUNT]; VRT1_HEADER_RING];
            // Start at the last slot so the very first snapshot lands in partition 0.
            self.vrt1_ring_cursor = VRT1_HEADER_RING - 1;
        }
        if self.empty_top.is_none() {
            self.empty_top = Some(empty_tlas(queue)?);
        }
        let rid = resource_id_public(self.empty_top.as_ref().expect("empty").structure.gpuResourceID());
        let mut live: Vec<(usize, u64)> = Vec::new();
        for slot in 1..=TOP_SLOTS {
            let Some(guest) = self.slot_to_guest[slot] else {
                continue;
            };
            let Some(&hash) = self.top_generation.get(&guest) else {
                continue;
            };
            let Some(tlas) = self.top.get(&(guest, hash)) else {
                continue;
            };
            live.push((slot, resource_id_public(tlas.structure.gpuResourceID())));
        }
        self.write_vrt1_header_slot(0, rid);
        for (slot, live_rid) in live {
            self.write_vrt1_header_slot(slot, live_rid);
        }
        let _ = self.snapshot_vrt1_header_ring();
        Ok(())
    }

    /// GPU VAs of the nine `IRRaytracingAccelerationStructureGPUHeader`s in partition `ring`.
    pub fn vrt1_header_vas_for(&self, ring: usize) -> [u64; VRT1_HEADER_COUNT] {
        let base = self
            .vrt1_headers
            .as_ref()
            .map(|b| b.gpuAddress())
            .unwrap_or(0);
        let ring = ring % VRT1_HEADER_RING;
        let part_off = (ring * VRT1_HEADER_COUNT * IR_AS_HEADER_BYTES) as u64;
        std::array::from_fn(|i| {
            if base == 0 {
                0
            } else {
                base + part_off + (i * IR_AS_HEADER_BYTES) as u64
            }
        })
    }

    /// GPU VAs of the nine `IRRaytracingAccelerationStructureGPUHeader`s in the active partition.
    pub fn vrt1_header_vas(&self) -> [u64; VRT1_HEADER_COUNT] {
        self.vrt1_header_vas_for(self.vrt1_ring_cursor)
    }

    /// Snapshot the current desired `vrt1_rids` into an immutable ring partition (advancing the
    /// ring whenever any slot rid changed so in-flight GPU frames never see overwritten headers).
    pub(crate) fn snapshot_vrt1_header_ring(&mut self) -> (usize, [u64; VRT1_HEADER_COUNT]) {
        if self.vrt1_ring_rids[self.vrt1_ring_cursor] != self.vrt1_rids {
            self.vrt1_ring_cursor = (self.vrt1_ring_cursor + 1) % VRT1_HEADER_RING;
            let ring = self.vrt1_ring_cursor;
            if let Some(buf) = self.vrt1_headers.as_ref() {
                let part_byte_off = ring * VRT1_HEADER_COUNT * IR_AS_HEADER_BYTES;
                let contrib_va = buf.gpuAddress() + VRT1_HEADERS_BYTES as u64;
                for (slot, &rid) in self.vrt1_rids.iter().enumerate() {
                    let header = ir_as_slot_header(rid, contrib_va);
                    // SAFETY: shared buffer sized for VRT1_HEADER_RING * VRT1_HEADER_COUNT headers;
                    // ring partition is distinct from in-flight frames (4-deep vs 2-3 frames in flight).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            header.as_ptr(),
                            buf.contents()
                                .as_ptr()
                                .cast::<u8>()
                                .add(part_byte_off + slot * IR_AS_HEADER_BYTES),
                            IR_AS_HEADER_BYTES,
                        );
                    }
                }
            }
            self.vrt1_ring_rids[ring] = self.vrt1_rids;
        }
        let ring = self.vrt1_ring_cursor;
        (ring, self.vrt1_header_vas_for(ring))
    }

    /// VRT1 live slot `1..=8` for a TLAS guest VA, if assigned.
    pub fn tlas_slot(&self, guest_va: u64) -> Option<u32> {
        self.tlas_slots.get(&guest_va).copied()
    }

    /// Assign (or reuse) a live VRT1 slot `1..=8` for `guest_va` and refresh its IR header.
    fn assign_tlas_slot(&mut self, guest_va: u64, resource_id: u64) -> u32 {
        let slot = if let Some(&s) = self.tlas_slots.get(&guest_va) {
            s
        } else {
            let free = (1..=TOP_SLOTS as u32).find(|&s| self.slot_to_guest[s as usize].is_none());
            let slot = free.unwrap_or_else(|| {
                let mut s = self.vrt1_steal;
                if s < 1 || s > TOP_SLOTS as u32 {
                    s = 1;
                }
                self.vrt1_steal = if s >= TOP_SLOTS as u32 { 1 } else { s + 1 };
                s
            });
            if let Some(old) = self.slot_to_guest[slot as usize] {
                self.tlas_slots.remove(&old);
                if let Some(hash) = self.top_generation.remove(&old)
                    && let Some(old_tlas) = self.top.remove(&(old, hash))
                {
                    self.retire_as(old_tlas.structure);
                }
                if let Some(ring) = self.tlas_pool.remove(&old) {
                    for s in ring.structures.into_iter().flatten() {
                        self.retire_as(s);
                    }
                }
                if self.latest_top.is_some_and(|(va, _)| va == old) {
                    self.latest_top = None;
                    self.ir_as_header_rid = 0;
                }
            }
            self.slot_to_guest[slot as usize] = Some(guest_va);
            self.tlas_slots.insert(guest_va, slot);
            slot
        };
        self.write_vrt1_header_slot(slot as usize, resource_id);
        slot
    }

    fn write_vrt1_header_slot(&mut self, slot: usize, resource_id: u64) {
        if slot >= VRT1_HEADER_COUNT {
            return;
        }
        // Record desired resource ID; `snapshot_vrt1_header_ring` copies into a fresh ring
        // partition at GPU encode time so in-flight GPU frames never race with CPU overwrites.
        self.vrt1_rids[slot] = resource_id;
    }

    /// Build or reuse a BLAS from live title triangle buffers (Stage 4; batched, no sync wait).
    /// `geom_sig` is the geometry-descriptor signature; `is_update` is `PERFORM_UPDATE` only.
    /// `allow_update` (`ALLOW_UPDATE`) marks the AS refittable for later skinned updates.
    pub fn ensure_blas<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        geometries: &[LiveTriangleGeom<'_>],
        geom_sig: u64,
        is_update: bool,
        allow_update: bool,
    ) -> Result<&'a MetalBvh, Fallback> {
        objc2::rc::autoreleasepool(|_| {
            self.ensure_blas_inner(
                queue,
                guest_va,
                content_hash,
                geometries,
                geom_sig,
                is_update,
                allow_update,
            )
        })
    }

    fn ensure_blas_inner<'a>(
        &'a mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        geometries: &[LiveTriangleGeom<'_>],
        geom_sig: u64,
        is_update: bool,
        allow_update: bool,
    ) -> Result<&'a MetalBvh, Fallback> {
        let key = (guest_va, content_hash);
        // Dynamic/skinned BLASes (`is_update` or `allow_update`) keep the same descriptor hash
        // across frames while GPU skinning updates their vertices; never return a stale cache hit.
        if !is_update && !allow_update && self.bottom.contains_key(&key) {
            self.cached += 1;
            self.blas_sig.insert(guest_va, geom_sig);
            self.touch_blas(guest_va);
            return Ok(self.bottom.get(&key).expect("contains"));
        }
        // Static mesh re-submitted with identical geometry: skip Metal rebuild (touch LRU only).
        if !is_update
            && !allow_update
            && self.blas_sig.get(&guest_va) == Some(&geom_sig)
            && let Some(&live_hash) = self.bottom_generation.get(&guest_va)
            && self.bottom.contains_key(&(guest_va, live_hash))
        {
            self.deduped += 1;
            self.cached += 1;
            self.touch_blas(guest_va);
            return Ok(self
                .bottom
                .get(&(guest_va, live_hash))
                .expect("live sig hit"));
        }
        let current_write_epoch = self.gpu_writes.current_epoch();
        let prev_epoch = self.blas_build_epoch.get(&guest_va).copied();
        let refittable = allow_update || is_update;
        let live_sig = if refittable {
            live_geom_sig(geometries)
        } else {
            0
        };
        let mut strict_write_gens = if refittable {
            Vec::with_capacity(geometries.len())
        } else {
            Vec::new()
        };
        // Static builds (`!is_update && !allow_update`) dedup via `content_hash`/`geom_sig` above
        // and never enter `strict_skip`, so skip CPU `blake3` hashing of static title buffers.
        if refittable {
            for g in geometries {
                let summary = inspect_geom_deps_with_work_done(
                    self,
                    g,
                    prev_epoch,
                    crate::gfx::work_done,
                );
                strict_write_gens.push(summary.strict_gens);
            }
        }
        let structural_match = is_update
            && self.blas_sig.get(&guest_va) == Some(&geom_sig)
            && self.blas_live_sig.get(&guest_va) == Some(&live_sig)
            && self.bottom_generation.get(&guest_va) == Some(&content_hash)
            && self.bottom.contains_key(&key);
        // Matching quiescent Known digests (or immutable decoded) prove unchanged bytes; in-flight
        // writes stay Unknown and fail closed. Pool poison alone must not block skip.
        let strict_skip = structural_match
            && self
                .blas_write_gens
                .get(&guest_va)
                .is_some_and(|prev| blas_write_gens_allow_unchanged_reuse(prev, &strict_write_gens));
        if strict_skip {
            self.refit_skipped = self.refit_skipped.wrapping_add(1);
            self.cached = self.cached.wrapping_add(1);
            self.blas_build_epoch.insert(guest_va, current_write_epoch);
            self.touch_blas(guest_va);
            return Ok(self.bottom.get(&key).expect("unchanged hit"));
        }
        // PERFORM_UPDATE: refit/rebuild into a 4-deep ring slot (never mutating an in-flight BLAS).
        if is_update
            && let Some(&live_hash) = self.bottom_generation.get(&guest_va)
            && let Some(existing) = self.bottom.get(&(guest_va, live_hash)).cloned()
        {
            let updated = update_live_blas(self, queue, guest_va, geometries, &existing)?;
            if let Some(old) = self.bottom_generation.insert(guest_va, content_hash)
                && old != content_hash
                && let Some(old_bvh) = self.bottom.remove(&(guest_va, old))
            {
                self.retire_as(old_bvh.structure.clone());
            }
            self.refitted += 1;
            self.blas_sig.insert(guest_va, geom_sig);
            self.blas_live_sig.insert(guest_va, live_sig);
            self.blas_write_gens.insert(guest_va, strict_write_gens);
            self.blas_build_epoch.insert(guest_va, current_write_epoch);
            self.bottom.insert(key, updated);
            self.touch_blas(guest_va);
            return Ok(self.bottom.get(&key).expect("just inserted"));
        }
        let bvh = build_live_blas(self, queue, geometries, refittable, None)?;
        if let Some(ring) = self.blas_refit_pool.get_mut(&guest_va) {
            ring.refit_count = 0;
            ring.last_usage = refittable.then(blas_refit_usage);
        }
        let structure = (!refittable).then(|| bvh.structure.clone());
        self.publish_fresh_blas_with_cap(
            guest_va,
            content_hash,
            geom_sig,
            strict_write_gens,
            Rc::new(bvh),
            max_live_blas(),
        );
        if refittable {
            self.blas_live_sig.insert(guest_va, live_sig);
            self.blas_build_epoch.insert(guest_va, current_write_epoch);
        } else {
            self.blas_live_sig.remove(&guest_va);
            self.blas_build_epoch.remove(&guest_va);
        }
        if let Some(structure) = structure {
            self.enqueue_compact_size_query(queue, guest_va, content_hash, &structure);
        }
        Ok(self.bottom.get(&key).expect("just inserted"))
    }

    /// Evict old BLASes before inserting a freshly built `(guest_va, content_hash)` so the new
    /// entry (not yet in `tlas_blas_refs` or `bottom_lru`) can never self-evict from
    /// `bottom_generation` and leave an unresolvable orphan in `bottom`.
    fn publish_fresh_blas_with_cap(
        &mut self,
        guest_va: u64,
        content_hash: u64,
        geom_sig: u64,
        next_write_gens: Vec<BlasGeomWriteGens>,
        bvh: Rc<MetalBvh>,
        cap: usize,
    ) {
        self.evict_blas_if_needed_with_cap(cap, Some(guest_va));
        if let Some(old) = self.bottom_generation.insert(guest_va, content_hash)
            && old != content_hash
            && let Some(old_bvh) = self.bottom.remove(&(guest_va, old))
        {
            self.retire_as(old_bvh.structure.clone());
        }
        // Fresh geometry build: this VA is a root again (clear any prior alias role).
        self.clear_blas_alias(guest_va);
        self.built += 1;
        self.blas_sig.insert(guest_va, geom_sig);
        if next_write_gens.is_empty() {
            self.blas_write_gens.remove(&guest_va);
        } else {
            self.blas_write_gens.insert(guest_va, next_write_gens);
        }
        self.bottom.insert((guest_va, content_hash), bvh);
        self.touch_blas(guest_va);
    }

    /// Build a TLAS from live instance descs (batched); publishes as latest. No sync wait.
    pub fn ensure_tlas(
        &mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        instances: &[LiveInstance],
    ) -> Result<&MetalTlas, Fallback> {
        objc2::rc::autoreleasepool(|_| {
            self.ensure_tlas_inner(queue, guest_va, content_hash, instances)
        })
    }

    fn ensure_tlas_inner(
        &mut self,
        queue: &CommandQueue,
        guest_va: u64,
        content_hash: u64,
        instances: &[LiveInstance],
    ) -> Result<&MetalTlas, Fallback> {
        let key = (guest_va, content_hash);
        if self.top.contains_key(&key) {
            self.cached += 1;
            let (n, rid) = {
                let tlas = self.top.get(&key).expect("contains");
                (
                    tlas.instance_nodes.len() as u64,
                    resource_id_public(tlas.structure.gpuResourceID()),
                )
            };
            let _ = self.assign_tlas_slot(guest_va, rid);
            self.consider_latest_tlas(key, n);
            self.touch_tlas_blas_refs(guest_va, instances);
            return Ok(self.top.get(&key).expect("contains"));
        }

        // Resolve BLAS children + generations once; reuse scratch buffers to avoid 5k-element
        // per-TLAS heap allocations during outdoor driving/shooting scenes.
        let mut resolved = std::mem::take(&mut self.tlas_resolve_scratch);
        resolved.clear();
        resolved.reserve(instances.len());
        let mut blas_gens = std::mem::take(&mut self.tlas_blas_gens_scratch);
        blas_gens.clear();
        blas_gens.reserve(instances.len());
        let has_aliases = !self.blas_alias.is_empty();
        for inst in instances {
            let va = inst.blas_va;
            if let Some(&h) = self.bottom_generation.get(&va) {
                blas_gens.push(h);
                let child = self.bottom.get(&(va, h)).cloned().or_else(|| {
                    has_aliases.then(|| {
                        let root = resolve_blas_alias_root(&self.blas_alias, va);
                        self.bottom.get(&(root, h)).cloned()
                    }).flatten()
                });
                resolved.push(child);
            } else if has_aliases {
                let root = resolve_blas_alias_root(&self.blas_alias, va);
                let hash = self.bottom_generation.get(&root).copied();
                blas_gens.push(hash.unwrap_or(0));
                resolved.push(hash.and_then(|h| self.bottom.get(&(root, h)).cloned()));
            } else {
                blas_gens.push(0);
                resolved.push(None);
            }
        }

        let dev = queue.device();
        let mut records_buf = std::mem::take(&mut self.tlas_records_scratch);
        let mut indices_buf = std::mem::take(&mut self.tlas_indices_scratch);
        let mut child_vas_buf = std::mem::take(&mut self.tlas_child_vas_scratch);
        let prepared = collect_live_tlas_records_into(
            instances,
            |i| {
                resolved
                    .get(i)
                    .and_then(|o| o.as_deref())
                    .filter(|c| std::ptr::eq(&*c.structure.device(), &*dev))
            },
            &mut records_buf,
            &mut indices_buf,
            &mut child_vas_buf,
        );
        self.tlas_indices_scratch = indices_buf;
        let (records, children, child_vas, input_fp) = match prepared {
            Ok(children) => {
                let mut child_rids = std::mem::take(&mut self.tlas_child_rids_scratch);
                child_rids.clear();
                child_rids.reserve(children.len());
                for c in &children {
                    child_rids.push(resource_id_public(c.gpuResourceID()));
                }
                let fp = tlas_metal_fingerprint(&records_buf, &child_rids, &blas_gens);
                self.tlas_child_rids_scratch = child_rids;
                self.tlas_blas_gens_scratch = blas_gens;
                if tlas_input_dedup_enabled()
                    && self.tlas_input_fp.get(&guest_va) == Some(&fp)
                    && let Some(&live_hash) = self.top_generation.get(&guest_va)
                    && let Some(existing) = self.top.get(&(guest_va, live_hash))
                {
                    let clone = MetalTlas {
                        structure: existing.structure.clone(),
                        instance_nodes: existing.instance_nodes.clone(),
                        children: existing.children.clone(),
                    };
                    self.tlas_records_scratch = records_buf;
                    self.tlas_child_vas_scratch = child_vas_buf;
                    self.tlas_resolve_scratch = resolved;
                    self.tlas_deduped = self.tlas_deduped.wrapping_add(1);
                    self.cached = self.cached.wrapping_add(1);
                    self.touch_tlas_blas_refs(guest_va, instances);
                    self.set_latest_tlas(guest_va, content_hash, clone);
                    return Ok(self.top.get(&key).expect("just remapped"));
                }
                (records_buf, children, child_vas_buf, Some(fp))
            }
            Err(e) => {
                self.tlas_records_scratch = records_buf;
                self.tlas_child_vas_scratch = child_vas_buf;
                self.tlas_blas_gens_scratch = blas_gens;
                self.tlas_resolve_scratch = resolved;
                return Err(e);
            }
        };

        self.tlas_misses = self.tlas_misses.wrapping_add(1);
        // Avoid 64 MiB compact drains on every transform-hashed TLAS miss (STATIC_CAP RTGI).
        if should_drain_compactions_on_tlas_miss(
            !self.top_generation.contains_key(&guest_va),
            self.tlas_misses,
            blas_compact_drain_cadence(),
        ) {
            self.drain_ready_compactions(queue);
        }
        let tlas = {
            let built = build_live_tlas_from_records(self, queue, guest_va, records, children, child_vas);
            self.tlas_resolve_scratch = resolved;
            built?
        };
        if let Some(fp) = input_fp {
            self.tlas_input_fp.insert(guest_va, fp);
        }
        // Pooled rebuilds reuse AS memory; only count a fresh guest VA as "built".
        if !self.top_generation.contains_key(&guest_va) {
            self.built += 1;
        } else {
            self.refitted += 1;
        }
        self.touch_tlas_blas_refs(guest_va, instances);
        self.set_latest_tlas(guest_va, content_hash, tlas);
        Ok(self.top.get(&key).expect("just inserted"))
    }

    fn touch_tlas_blas_refs(&mut self, tlas_va: u64, instances: &[LiveInstance]) {
        let mut refs = self.tlas_blas_refs.remove(&tlas_va).unwrap_or_default();
        refs.clear();
        refs.reserve(instances.len());
        self.blas_touch_gen = self.blas_touch_gen.saturating_add(1);
        let tick = self.blas_touch_gen;
        let has_aliases = !self.blas_alias.is_empty();
        let mut last_va = u64::MAX;
        for inst in instances {
            let va = inst.blas_va;
            if va == last_va {
                continue;
            }
            last_va = va;
            let prev = self.bottom_lru.insert(va, tick);
            if prev == Some(tick) {
                // Already recorded in `refs` (and alias root touched) for this TLAS touch.
                continue;
            }
            refs.push(va);
            if has_aliases {
                let root = resolve_blas_alias_root(&self.blas_alias, va);
                if root != va {
                    self.bottom_lru.insert(root, tick);
                    refs.push(root);
                }
            }
        }
        self.tlas_blas_refs.insert(tlas_va, refs);
    }

    fn touch_blas(&mut self, guest_va: u64) {
        self.blas_touch_gen = self.blas_touch_gen.saturating_add(1);
        let tick = self.blas_touch_gen;
        self.bottom_lru.insert(guest_va, tick);
        if !self.blas_alias.is_empty() {
            let root = resolve_blas_alias_root(&self.blas_alias, guest_va);
            if root != guest_va {
                self.bottom_lru.insert(root, tick);
            }
        }
    }

    fn record_alias(&mut self, dest: u64, source: u64) {
        let root = resolve_blas_alias_root(&self.blas_alias, source);
        let old = self.blas_alias.get(&dest).copied();
        if old == Some(root) && root != dest {
            return;
        }
        if let Some(prev_root) = old {
            if let Some(cnt) = self.blas_alias_targets.get_mut(&prev_root) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.blas_alias_targets.remove(&prev_root);
                }
            }
        }
        if root != dest {
            self.blas_alias.insert(dest, root);
            *self.blas_alias_targets.entry(root).or_insert(0) += 1;
        } else {
            self.blas_alias.remove(&dest);
        }
    }

    /// O(1) fast-path alias cleanup on dynamic BLAS refits: avoids scanning thousands of static
    /// `blas_alias` entries when `guest_va` is neither an alias nor an alias target.
    fn clear_blas_alias(&mut self, guest_va: u64) {
        let is_dst = self.blas_alias.contains_key(&guest_va);
        let is_src = self.blas_alias_targets.contains_key(&guest_va);
        if !is_dst && !is_src {
            return;
        }
        clear_stale_blas_alias(&mut self.blas_alias, guest_va);
        self.rebuild_blas_alias_targets();
    }

    fn rebuild_blas_alias_targets(&mut self) {
        self.blas_alias_targets.clear();
        for &root in self.blas_alias.values() {
            *self.blas_alias_targets.entry(root).or_insert(0) += 1;
        }
    }

    fn current_retire_build_serial(&self) -> u64 {
        let cur = self.build_serial();
        if self.pending_cb.is_some() && self.build_event.is_some() {
            cur.saturating_add(1)
        } else {
            cur
        }
    }

    fn retire_as(&mut self, structure: AccelerationStructure) {
        let build_serial = self.current_retire_build_serial();
        let work_mark = crate::gfx::work_mark();
        self.retired_as.push_back((build_serial, work_mark, structure));
    }

    fn drain_retired_as(&mut self) -> usize {
        if self.retired_as.is_empty() {
            return 0;
        }
        let signaled = self
            .build_event
            .as_ref()
            .map_or(0, |ev| ev.signaledValue());
        drain_retired_queue(&mut self.retired_as, signaled, crate::gfx::work_done)
    }

    /// Evict least-recently-referenced-by-TLAS BLASes in batches (avoiding O(N) per-build scans),
    /// never dropping BLASes currently referenced by any live TLAS or `keep_va` (and its root).
    fn evict_blas_if_needed(&mut self, keep_va: Option<u64>) {
        self.evict_blas_if_needed_with_cap(max_live_blas(), keep_va);
    }

    fn evict_blas_if_needed_with_cap(&mut self, cap: usize, keep_va: Option<u64>) {
        self.drain_retired_as();
        if self.bottom.len() < cap {
            return;
        }
        // First retire stale old-generation `(va, old_hash)` entries no longer tracked as current.
        let stale_keys: Vec<(u64, u64)> = self
            .bottom
            .keys()
            .copied()
            .filter(|&(va, hash)| self.bottom_generation.get(&va).copied() != Some(hash))
            .collect();
        for key in stale_keys {
            if let Some(bvh) = self.bottom.remove(&key) {
                self.retire_as(bvh.structure.clone());
            }
        }
        if self.bottom.len() < cap {
            return;
        }
        let protected = blas_eviction_protected(&self.tlas_blas_refs, &self.blas_alias, keep_va);
        let victims = select_blas_eviction_victims(
            &self.bottom_generation,
            &self.bottom_lru,
            &protected,
            self.bottom.len(),
            cap,
        );
        for old_va in victims {
            if let Some(hash) = self.bottom_generation.remove(&old_va)
                && let Some(bvh) = self.bottom.remove(&(old_va, hash))
            {
                self.retire_as(bvh.structure.clone());
            }
            self.bottom_lru.remove(&old_va);
            self.clear_blas_alias(old_va);
            self.blas_sig.remove(&old_va);
            self.blas_write_gens.remove(&old_va);
            self.blas_live_sig.remove(&old_va);
            self.blas_build_epoch.remove(&old_va);
            if let Some(ring) = self.blas_refit_pool.remove(&old_va) {
                for s in ring.structures.into_iter().flatten() {
                    self.retire_as(s);
                }
            }
        }
    }

    /// Latest BLAS content hash for `guest_va`, if any (follows compact aliases).
    pub fn blas_hash(&self, guest_va: u64) -> Option<u64> {
        self.bottom_generation
            .get(&guest_va)
            .copied()
            .or_else(|| {
                let root = resolve_blas_alias_root(&self.blas_alias, guest_va);
                self.bottom_generation.get(&root).copied()
            })
    }

    /// Whether a live BLAS is cached for `guest_va` (or a resolved compact alias root).
    pub fn has_blas(&self, guest_va: u64) -> bool {
        if self.bottom_generation.contains_key(&guest_va) {
            return true;
        }
        let root = resolve_blas_alias_root(&self.blas_alias, guest_va);
        root != guest_va && self.bottom_generation.contains_key(&root)
    }

    /// `Some(true)` if the live BLAS was built refittable (dynamic/skinned); `Some(false)` if
    /// static; `None` if no live BLAS exists for `guest_va` (follows compact aliases).
    pub fn blas_is_dynamic(&self, guest_va: u64) -> Option<bool> {
        let root = if self.bottom_generation.contains_key(&guest_va) {
            guest_va
        } else {
            let root = resolve_blas_alias_root(&self.blas_alias, guest_va);
            if root == guest_va || !self.bottom_generation.contains_key(&root) {
                return None;
            }
            root
        };
        let hash = *self.bottom_generation.get(&root)?;
        self.bottom
            .get(&(guest_va, hash))
            .or_else(|| self.bottom.get(&(root, hash)))
            .map(|b| b.refittable)
    }

    /// `(blas_live, tlas_live, latest_tlas_instances, tlas_max_instances, blas_aliases)`.
    pub fn feed_stats(&self) -> (u64, u64, u64, u64, u64) {
        let instances = self
            .latest_top
            .and_then(|key| self.top.get(&key))
            .map(|t| t.instance_nodes.len() as u64)
            .unwrap_or(0);
        (
            self.bottom.len() as u64,
            self.top.len() as u64,
            instances,
            self.tlas_max_instances.max(instances),
            self.blas_alias.len() as u64,
        )
    }

    /// Alias `dst` to `src` (compact/copy/rehydrate); chains resolve to root and share `Rc`.
    pub fn copy_guest_as(&mut self, dst: u64, src: u64) {
        if dst == 0 || src == 0 || dst == src {
            return;
        }
        let root = resolve_blas_alias_root(&self.blas_alias, src);
        let src_hash = self
            .bottom_generation
            .get(&src)
            .copied()
            .or_else(|| self.bottom_generation.get(&root).copied());
        if let Some(hash) = src_hash {
            let shared = self
                .bottom
                .get(&(src, hash))
                .cloned()
                .or_else(|| self.bottom.get(&(root, hash)).cloned());
            if let Some(bvh) = shared {
                if let Some(old) = self.bottom_generation.insert(dst, hash)
                    && old != hash
                    && let Some(old_bvh) = self.bottom.remove(&(dst, old))
                {
                    self.retire_as(old_bvh.structure.clone());
                }
                self.bottom.insert((dst, hash), bvh);
                self.record_alias(dst, root);
                if let Some(sig) = self.blas_sig.get(&root).copied() {
                    self.blas_sig.insert(dst, sig);
                }
                self.touch_blas(dst);
                self.evict_blas_if_needed(Some(dst));
            }
        }
        if let Some(hash) = self.top_generation.get(&src).copied()
            && let Some(tlas) = self.top.get(&(src, hash))
        {
            let clone = MetalTlas {
                structure: tlas.structure.clone(),
                instance_nodes: tlas.instance_nodes.clone(),
                children: tlas.children.clone(),
            };
            self.set_latest_tlas(dst, hash, clone);
        }
    }

    /// Drop a BLAS guest VA from the live map (tests: overwrite/evict root while aliases remain).
    #[cfg(test)]
    pub fn drop_blas_for_test(&mut self, guest_va: u64) {
        if let Some(hash) = self.bottom_generation.remove(&guest_va) {
            self.bottom.remove(&(guest_va, hash));
        }
        self.bottom_lru.remove(&guest_va);
        if self.blas_alias.remove(&guest_va).is_some() {
            self.rebuild_blas_alias_targets();
        }
        self.blas_sig.remove(&guest_va);
    }

    /// Shared VRT1 IR header table (tests read slot 0's resource id).
    #[cfg(test)]
    pub(crate) fn vrt1_headers_for_test(&self) -> Option<&SharedBuffer> {
        self.vrt1_headers.as_ref()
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
    /// Dedicated secondary AS `MTLCommandQueue` (signals [`Self::hw_rt_sync_event`] for RTGI).
    pub(crate) fn hw_rt_build_queue(&self) -> Result<Retained<CommandQueue>, Fallback> {
        let mut cache = self.bvh_metal.borrow_mut();
        if cache.build_event.is_none() {
            cache.build_event = Some(
                self.dev
                    .newSharedEvent()
                    .ok_or(Fallback::MetalBuildFailed)?,
            );
        }
        if let Some(q) = cache.build_queue.as_ref() {
            return Ok(q.clone());
        }
        // Match graphics queues: 256 CB slots so early async flushes never stall the ring.
        const QUEUE_MAX_COMMAND_BUFFERS: usize = 256;
        let q = self
            .dev
            .newCommandQueueWithMaxCommandBufferCount(QUEUE_MAX_COMMAND_BUFFERS)
            .or_else(|| self.dev.newCommandQueue())
            .ok_or(Fallback::MetalBuildFailed)?;
        cache.build_queue = Some(q.clone());
        Ok(q)
    }

    /// Cross-queue sync for HW RT: wait on this event/value before tracing a TLAS built on `build_queue`.
    /// `value == 0` means no build has signaled yet (caller should skip the wait).
    pub(crate) fn hw_rt_sync_event(
        &self,
    ) -> Option<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> {
        let mut cache = self.bvh_metal.borrow_mut();
        // Commit pending BLAS/TLAS builds BEFORE sampling build_serial so the
        // compute/render wait actually waits for THIS frame's builds, not the previous frame's.
        cache.flush_pending_builds();
        let event = cache.build_event()?;
        let value = cache.build_serial();
        Some((event, value))
    }

    /// Zero-stall GPU-only ordering: signal `pre_build_event` after prior work on `queue`
    /// completes so the next `build_queue` CB waits on the GPU before VF6 sanitize / BLAS build.
    /// Fail-closed: event allocation or signal failure returns `Err` (caller must invalidate).
    pub fn hw_rt_order_after_queue(
        &self,
        queue: &crate::metal::Queue,
    ) -> Result<(), Fallback> {
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let tip = (queue.3.get(), queue.m3_submit_epoch(), queue.submitted_count());
        if tip == (0, 0, 0) && !queue.fence_started() {
            return Ok(());
        }
        let mut cache = self.bvh_metal.borrow_mut();
        if !queue.fence_started()
            && let Some(&(prev_tip, prev_serial)) = cache.ordered_queue_tips.get(&queue_id)
            && prev_tip == tip
        {
            let landed = prev_serial == 0
                || cache
                    .pre_build_event
                    .as_ref()
                    .is_some_and(|e| e.signaledValue() >= prev_serial);
            if !landed && prev_serial > cache.max_build_queue_pre_wait {
                cache.pending_pre_wait = cache.pending_pre_wait.max(prev_serial);
            }
            return Ok(());
        }
        let ev = match cache.pre_build_event.as_ref() {
            Some(e) => e.clone(),
            None => {
                let Some(e) = self.dev.newSharedEvent() else {
                    cache.order_errors = cache.order_errors.saturating_add(1);
                    HW_RT_ORDER_ERRORS.fetch_add(1, Ordering::Relaxed);
                    return Err(Fallback::MetalBuildFailed);
                };
                cache.pre_build_event = Some(e.clone());
                e
            }
        };
        let next = cache.pre_build_serial.wrapping_add(1);
        let (outcome, used_fallback) = match crate::gfx::attach_or_signal_mtl4_event_on_queue(
            queue,
            ProtocolObject::from_ref(&*ev),
            next,
        ) {
            Some(out) => (out, false),
            None => (
                queue.signal_event_gpu(ProtocolObject::from_ref(&*ev), next),
                true,
            ),
        };
        match outcome {
            crate::metal::SignalEventOutcome::Signaled => {
                cache.pre_build_serial = next;
                if used_fallback && crate::gfx::async_encode::enabled() {
                    cache.pre_build_async_pending = true;
                }
                let final_tip = (queue.3.get(), queue.m3_submit_epoch(), queue.submitted_count());
                if !queue.fence_started() {
                    cache.ordered_queue_tips.insert(queue_id, (final_tip, next));
                }
                if cache.pending_cb.is_some() {
                    cache.flush_pending_builds();
                }
                cache.pending_pre_wait = next;
                Ok(())
            }
            crate::metal::SignalEventOutcome::AlreadyIdle => {
                let final_tip = (queue.3.get(), queue.m3_submit_epoch(), queue.submitted_count());
                if !queue.fence_started() {
                    cache.ordered_queue_tips.insert(queue_id, (final_tip, 0));
                }
                Ok(())
            }
            crate::metal::SignalEventOutcome::Failed => {
                cache.order_errors = cache.order_errors.saturating_add(1);
                HW_RT_ORDER_ERRORS.fetch_add(1, Ordering::Relaxed);
                Err(Fallback::MetalBuildFailed)
            }
        }
    }

    /// Invalidate BLAS/TLAS output at `guest_va` after a failed order/signal/build.
    pub fn hw_rt_invalidate_as(&self, guest_va: u64) {
        self.bvh_metal.borrow_mut().invalidate_guest_as(guest_va);
    }

    /// Drop BLAS/TLAS whose guest VAs fall in released-pool ranges (TLAS-ref protected).
    pub fn hw_rt_invalidate_as_in_ranges(&self, ranges: &[(u64, u64)]) {
        self.bvh_metal
            .borrow_mut()
            .invalidate_guest_as_in_ranges(ranges);
    }

    pub fn hw_rt_order_errors(&self) -> u64 {
        self.bvh_metal.borrow().order_errors.max(hw_rt_order_error_count())
    }

    /// Returns the active ring slot of the dedicated RT `MTLResidencySet` (VRT1 headers + live
    /// TLASes + live BLASes), advancing and refreshing at most once per `build_serial`.
    pub(crate) fn hw_rt_residency_set(
        &self,
    ) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        if !self.residency_sets {
            return None;
        }
        let mut cache = self.bvh_metal.borrow_mut();
        cache.flush_pending_builds();
        let serial = cache.build_serial();
        let cur = cache.rt_residency_cursor % RT_RESIDENCY_RING;
        let has_cur = cache.rt_residency_sets[cur].is_some();
        let need_refresh = !has_cur || cache.rt_residency_serial != serial;
        let active_slot = if need_refresh {
            let cap_hint = cache.rt_residency_active_ptrs.len();
            let mut ptrs: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>> =
                Vec::with_capacity(cap_hint);
            let mut keys: Vec<usize> = Vec::with_capacity(cap_hint);
            let mut seen: HashSet<usize> =
                HashSet::with_capacity_and_hasher(cap_hint, Default::default());
            let mut retained: Vec<Retained<AnyObject>> = Vec::with_capacity(cap_hint);
            let mut push_alloc =
                |a: &ProtocolObject<dyn MTLAllocation>, retain: &dyn Fn() -> Retained<AnyObject>| {
                    let key = a as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
                    if seen.insert(key) {
                        keys.push(key);
                        ptrs.push(NonNull::from(a));
                        retained.push(retain());
                    }
                };
            if let Some(h) = cache.vrt1_headers.as_ref() {
                push_alloc(ProtocolObject::from_ref(&**h), &|| {
                    unsafe { Retained::cast_unchecked(h.clone()) }
                });
            }
            if let Some(h) = cache.ir_as_header.as_ref() {
                push_alloc(ProtocolObject::from_ref(&**h), &|| {
                    unsafe { Retained::cast_unchecked(h.clone()) }
                });
            }
            if let Some(empty) = cache.empty_top.as_ref() {
                push_alloc(ProtocolObject::from_ref(&*empty.structure), &|| {
                    unsafe { Retained::cast_unchecked(empty.structure.clone()) }
                });
            }
            for slot in 1..=TOP_SLOTS {
                let Some(guest) = cache.slot_to_guest[slot] else {
                    continue;
                };
                let Some(&hash) = cache.top_generation.get(&guest) else {
                    continue;
                };
                let Some(tlas) = cache.top.get(&(guest, hash)) else {
                    continue;
                };
                push_alloc(ProtocolObject::from_ref(&*tlas.structure), &|| {
                    unsafe { Retained::cast_unchecked(tlas.structure.clone()) }
                });
                for child in &tlas.children {
                    push_alloc(ProtocolObject::from_ref(&**child), &|| {
                        unsafe { Retained::cast_unchecked(child.clone()) }
                    });
                }
            }
            // Also keep latest_top resident for non-VRT1 fallback paths.
            if let Some(key) = cache.latest_top
                && let Some(tlas) = cache.top.get(&key)
            {
                push_alloc(ProtocolObject::from_ref(&*tlas.structure), &|| {
                    unsafe { Retained::cast_unchecked(tlas.structure.clone()) }
                });
                for child in &tlas.children {
                    push_alloc(ProtocolObject::from_ref(&**child), &|| {
                        unsafe { Retained::cast_unchecked(child.clone()) }
                    });
                }
            }
            keys.sort_unstable();
            if !rt_residency_needs_commit(has_cur, &cache.rt_residency_active_ptrs, &keys) {
                cache.rt_residency_serial = serial;
                cur
            } else {
                let next_slot = if !has_cur {
                    cur
                } else {
                    (cur + 1) % RT_RESIDENCY_RING
                };
                let set = match cache.rt_residency_sets[next_slot].clone() {
                    Some(s) => s,
                    None => {
                        let d = MTLResidencySetDescriptor::new();
                        let Ok(s) = self.dev.newResidencySetWithDescriptor_error(&d) else {
                            return None;
                        };
                        let s = crate::gfx::track_residency_set(s);
                        cache.rt_residency_sets[next_slot] = Some(s.clone());
                        s
                    }
                };
                set.removeAllAllocations();
                if let Some(ptr) = NonNull::new(ptrs.as_mut_ptr()) {
                    // SAFETY: every allocation in `ptrs` is retained in `retained`.
                    unsafe { set.addAllocations_count(ptr, ptrs.len()) };
                }
                set.commit();
                // Swap retained set AFTER commit so removed allocations stay alive until detached.
                cache.rt_residency_retained[next_slot] = retained;
                cache.rt_residency_active_ptrs = keys;
                cache.rt_residency_cursor = next_slot;
                cache.rt_residency_serial = serial;
                next_slot
            }
        } else {
            cur
        };
        cache.rt_residency_sets[active_slot].clone()
    }

    /// Attach a ring slot of the dedicated RT `MTLResidencySet` (VRT1 headers + live TLASes + live BLASes)
    /// to `cb`, advancing and refreshing at most once per `build_serial`. Returns `true` when active.
    pub(crate) fn hw_rt_use_residency_set(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> bool {
        if let Some(set) = self.hw_rt_residency_set() {
            cb.useResidencySet(&*set);
            true
        } else {
            false
        }
    }

    /// Fast VRT1 header-only bind when `rt_residency_set` already makes all TLASes/BLASes resident
    /// on the command buffer (zero per-dispatch `Vec<AccelerationStructure>` clone or `useResource`).
    pub(crate) fn hw_rt_vrt1_bind_headers_only(
        &self,
    ) -> Option<(SharedBuffer, usize, [u64; VRT1_HEADER_COUNT])> {
        static VRT1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *VRT1.get_or_init(|| {
            matches!(
                std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
                Some("vrt1") | Some("3")
            )
        });
        if !on {
            return None;
        }
        let _ = self.hw_rt_ensure_vrt1_slots();
        let mut cache = self.bvh_metal.borrow_mut();
        cache.flush_pending_builds();
        let headers = cache.vrt1_headers.as_ref()?.clone();
        let (ring_idx, vas) = cache.snapshot_vrt1_header_ring();
        Some((headers, ring_idx, vas))
    }

    /// Live BLAS from resolved Metal buffers (`BAREMETAL_HW_RT`).
    pub fn hw_rt_ensure_blas(
        &self,
        guest_va: u64,
        content_hash: u64,
        geometries: &[LiveTriangleGeom<'_>],
        geom_sig: u64,
        is_update: bool,
        allow_update: bool,
    ) -> Result<(), Fallback> {
        let queue = self.hw_rt_build_queue()?;
        self.bvh_metal
            .borrow_mut()
            .ensure_blas(
                &queue,
                guest_va,
                content_hash,
                geometries,
                geom_sig,
                is_update,
                allow_update,
            )
            .map(|_| ())
    }

    /// Fast static BLAS dedup check before decoding or building.
    pub fn hw_rt_blas_matches(&self, guest_va: u64, geom_sig: u64) -> bool {
        self.bvh_metal
            .borrow_mut()
            .blas_matches_static(guest_va, geom_sig)
    }

    /// Look up cached Xbox-decoded Float3 vertices (+ optional u16 indices) with element counts.
    pub fn hw_rt_get_decoded(
        &self,
        sig: u64,
    ) -> Option<(SharedBuffer, u32, Option<SharedBuffer>, u32)> {
        self.bvh_metal.borrow().get_decoded_upload(sig)
    }

    /// Look up cached decoded meshlet u16 index triples with `(ibuf, index_count, used_vertices)`.
    pub fn hw_rt_get_decoded_indices(&self, sig: u64) -> Option<(SharedBuffer, u32, u32)> {
        self.bvh_metal.borrow().get_decoded_index_upload(sig)
    }

    /// Cache Xbox-decoded Float3 vertices (+ optional u16 indices) by content signature.
    pub fn hw_rt_ensure_decoded(
        &self,
        sig: u64,
        vertices: &[u8],
        indices: Option<&[u8]>,
    ) -> Option<(SharedBuffer, Option<SharedBuffer>)> {
        self.bvh_metal
            .borrow_mut()
            .ensure_decoded_upload(&self.dev, sig, vertices, indices)
            .ok()
    }

    /// Cache decoded meshlet u16 index triples (with `used` = `max_idx + 1`) by content signature.
    pub fn hw_rt_ensure_decoded_indices(
        &self,
        sig: u64,
        indices: &[u8],
        used: u32,
    ) -> Option<SharedBuffer> {
        self.bvh_metal
            .borrow_mut()
            .ensure_decoded_index_upload(&self.dev, sig, indices, used)
            .ok()
    }

    /// In-place BLAS refits that reused an existing Metal acceleration structure.
    pub fn hw_rt_blas_refitted(&self) -> u64 {
        self.bvh_metal.borrow().refitted()
    }

    /// Static BLAS rebuilds skipped by geometry-signature dedup.
    pub fn hw_rt_blas_deduped(&self) -> u64 {
        self.bvh_metal.borrow().deduped()
    }

    /// TLAS GPU builds skipped by identical Metal instance descs + BLAS gens/RIDs.
    pub fn hw_rt_tlas_deduped(&self) -> u64 {
        self.bvh_metal.borrow().tlas_deduped()
    }

    /// Live TLAS; publishes as latest bind target.
    pub fn hw_rt_ensure_tlas(
        &self,
        guest_va: u64,
        content_hash: u64,
        instances: &[LiveInstance],
    ) -> Result<(), Fallback> {
        let queue = self.hw_rt_build_queue()?;
        {
            let mut cache = self.bvh_metal.borrow_mut();
            cache.ensure_tlas(&queue, guest_va, content_hash, instances)?;
        }
        Ok(())
    }

    /// Commits any pending async HW-RT builds once per drain batch when `BAREMETAL_ASYNC_RT_QUEUE=1`
    /// so `build_queue` runs AS builds concurrently with raster without per-TLAS `CrossQueue` flushes.
    pub fn hw_rt_flush_async_builds(&self) {
        if async_rt_queue_enabled() {
            self.bvh_metal.borrow_mut().flush_pending_builds();
        }
    }

    /// In-process count of unchanged immutable-decoded PERFORM_UPDATE skips.
    pub fn hw_rt_blas_refit_skipped(&self) -> u64 {
        self.bvh_metal.borrow().refit_skipped()
    }

    /// Allocate the nine-slot VRT1 IR header table (slot 0 = empty TLAS).
    pub fn hw_rt_ensure_vrt1_slots(&self) -> Result<(), Fallback> {
        let queue = self.hw_rt_build_queue()?;
        self.bvh_metal.borrow_mut().ensure_vrt1_slot_table(&queue)
    }

    /// GPU VAs of the nine VRT1 `IRRaytracingAccelerationStructureGPUHeader`s.
    pub fn hw_rt_vrt1_header_vas(&self) -> [u64; VRT1_HEADER_COUNT] {
        self.bvh_metal.borrow().vrt1_header_vas()
    }

    /// VRT1 live slot `1..=8` for a TLAS guest VA, if assigned.
    pub fn hw_rt_tlas_slot(&self, guest_va: u64) -> Option<u32> {
        self.bvh_metal.borrow().tlas_slot(guest_va)
    }

    /// Whether a BLAS for `guest_va` is already in the live cache.
    pub fn hw_rt_has_blas(&self, guest_va: u64) -> bool {
        self.bvh_metal.borrow().has_blas(guest_va)
    }

    /// `Some(true)` = dynamic/refittable BLAS; `Some(false)` = static; `None` = missing.
    pub fn hw_rt_blas_is_dynamic(&self, guest_va: u64) -> Option<bool> {
        self.bvh_metal.borrow().blas_is_dynamic(guest_va)
    }

    /// Batched TLAS instance BLAS lookup under a single `RefCell` borrow: returns
    /// `(present_count, missed_count)` and, when `need_dynamic`, fills `out_dynamic` 1:1 with
    /// `blas_vas` (`false` for missing/static, `true` for dynamic/refittable).
    pub fn hw_rt_classify_tlas_instances(
        &self,
        blas_vas: &[u64],
        need_dynamic: bool,
        out_dynamic: &mut Vec<bool>,
    ) -> (u64, u64) {
        let cache = self.bvh_metal.borrow();
        let mut present = 0u64;
        let mut missed = 0u64;
        if need_dynamic {
            out_dynamic.clear();
            out_dynamic.reserve(blas_vas.len());
            for &va in blas_vas {
                match cache.blas_is_dynamic(va) {
                    Some(d) => {
                        present += 1;
                        out_dynamic.push(d);
                    }
                    None => {
                        missed += 1;
                        out_dynamic.push(false);
                    }
                }
            }
        } else {
            for &va in blas_vas {
                if cache.has_blas(va) {
                    present += 1;
                } else {
                    missed += 1;
                }
            }
        }
        (present, missed)
    }

    /// `(blas_live, tlas_live, latest_instances, tlas_max_instances, blas_aliases)`.
    pub fn hw_rt_feed_stats(&self) -> (u64, u64, u64, u64, u64) {
        self.bvh_metal.borrow().feed_stats()
    }

    /// Alias AS guest addresses after a builder copy.
    pub fn hw_rt_copy_as(&self, dst: u64, src: u64) {
        self.bvh_metal.borrow_mut().copy_guest_as(dst, src);
    }

    /// TLAS + BLASes + IR AS header (MSC STRUCTURE heap entry points at the header, not the raw id).
    pub(crate) fn hw_rt_tlas_bind(
        &self,
    ) -> Option<(AccelerationStructure, Vec<AccelerationStructure>, SharedBuffer, u64)> {
        let mut cache = self.bvh_metal.borrow_mut();
        // Commit any batched AS builds before shaders read the TLAS (no GPU wait here).
        cache.flush_pending_builds();
        let (tlas, children) = if let Some(key) = cache.latest_top
            && let Some(tlas) = cache.top.get(&key)
        {
            (tlas.structure.clone(), tlas.children.clone())
        } else {
            if cache.empty_top.is_none() {
                let queue = self.dev.newCommandQueue()?;
                match empty_tlas(&queue) {
                    Ok(tlas) => cache.empty_top = Some(tlas),
                    Err(_) => return None,
                }
            }
            let tlas = cache.empty_top.as_ref()?;
            (tlas.structure.clone(), tlas.children.clone())
        };
        let rid = resource_id_public(tlas.gpuResourceID());
        let header = cache.ensure_ir_as_header(&self.dev, rid)?.clone();
        let header_va = header.gpuAddress();
        Some((tlas, children, header, header_va))
    }

    /// VRT1 multi-slot bind: all live TLASes (empty + slots 1..=8), their BLAS children,
    /// the 4-deep ring IR header buffer, the active ring index, and its 9 GPU VAs.
    pub(crate) fn hw_rt_vrt1_bind(
        &self,
    ) -> Option<(
        Vec<AccelerationStructure>,
        Vec<AccelerationStructure>,
        SharedBuffer,
        usize,
        [u64; VRT1_HEADER_COUNT],
    )> {
        static VRT1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *VRT1.get_or_init(|| {
            matches!(
                std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
                Some("vrt1") | Some("3")
            )
        });
        if !on {
            return None;
        }
        let _ = self.hw_rt_ensure_vrt1_slots();
        let mut cache = self.bvh_metal.borrow_mut();
        cache.flush_pending_builds();
        let headers = cache.vrt1_headers.as_ref()?.clone();
        let (ring_idx, vas) = cache.snapshot_vrt1_header_ring();
        let mut tlases = Vec::with_capacity(VRT1_HEADER_COUNT);
        let mut children = Vec::new();
        if let Some(empty) = cache.empty_top.as_ref() {
            tlases.push(empty.structure.clone());
        }
        for slot in 1..=TOP_SLOTS {
            let Some(guest) = cache.slot_to_guest[slot] else {
                continue;
            };
            let Some(&hash) = cache.top_generation.get(&guest) else {
                continue;
            };
            let Some(tlas) = cache.top.get(&(guest, hash)) else {
                continue;
            };
            tlases.push(tlas.structure.clone());
            children.extend(tlas.children.iter().cloned());
        }
        Some((tlases, children, headers, ring_idx, vas))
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

/// Bounded walk (`dst → root`, ≤16 hops) so `A ← B ← C` resolves `C` to `A`.
#[inline]
fn resolve_blas_alias_root(aliases: &HashMap<u64, u64>, mut va: u64) -> u64 {
    if aliases.is_empty() {
        return va;
    }
    for _ in 0..16 {
        match aliases.get(&va).copied() {
            Some(root) if root != va => va = root,
            _ => break,
        }
    }
    va
}

/// Insert `dest → root` after resolving `source`; never stores a self-alias.
fn record_blas_alias(aliases: &mut HashMap<u64, u64>, dest: u64, source: u64) {
    let root = resolve_blas_alias_root(aliases, source);
    if root != dest {
        aliases.insert(dest, root);
    } else {
        aliases.remove(&dest);
    }
}

/// On a fresh, evicted, or invalidated BLAS at `guest_va`: drop its alias entry; retarget any
/// `* → guest_va` to its prior root, or remove dangling `* → guest_va` entries when `guest_va`
/// itself was the root (so later VA reuse cannot alias surviving copies to unrelated geometry).
fn clear_stale_blas_alias(aliases: &mut HashMap<u64, u64>, guest_va: u64) {
    let prior_root = aliases
        .get(&guest_va)
        .copied()
        .filter(|&root| root != guest_va);
    aliases.remove(&guest_va);
    match prior_root {
        Some(root) => {
            let retarget: Vec<u64> = aliases
                .iter()
                .filter_map(|(&dst, &src)| (src == guest_va).then_some(dst))
                .collect();
            for dst in retarget {
                record_blas_alias(aliases, dst, root);
            }
        }
        None => {
            aliases.retain(|_, src| *src != guest_va);
        }
    }
}

/// Hash of BLAS layout fields that affect Metal AS sizes (not buffer pointers/data).
fn blas_geom_layout_hash(geometries: &[LiveTriangleGeom<'_>], usage_bits: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    geometries.len().hash(&mut hasher);
    usage_bits.hash(&mut hasher);
    for g in geometries {
        g.vertex_count.hash(&mut hasher);
        g.vertex_stride.hash(&mut hasher);
        g.vertex_format.hash(&mut hasher);
        g.index_count.hash(&mut hasher);
        g.index_stride.hash(&mut hasher);
        g.opaque.hash(&mut hasher);
        g.transform.is_some().hash(&mut hasher);
    }
    hasher.finish()
}

fn live_blas_descriptor(
    geometries: &[LiveTriangleGeom<'_>],
) -> Result<
    (
        Retained<MTLPrimitiveAccelerationStructureDescriptor>,
        Vec<Retained<MTLAccelerationStructureTriangleGeometryDescriptor>>,
    ),
    Fallback,
> {
    if geometries.is_empty() {
        return Err(Fallback::Empty);
    }
    let mut descriptors: Vec<Retained<MTLAccelerationStructureTriangleGeometryDescriptor>> =
        Vec::with_capacity(geometries.len());
    let mut non_empty = 0usize;
    for g in geometries {
        let triangles = MTLAccelerationStructureTriangleGeometryDescriptor::new();
        triangles.setOpaque(g.opaque);
        if g.vertex_count == 0 {
            // Preserve 1:1 D3D12 geometry index with a 0-triangle placeholder (matches metalx).
            triangles.setVertexBuffer(Some(g.vertex));
            triangles.setVertexStride(12);
            triangles.setVertexFormat(MTLAttributeFormat::Float3);
            triangles.setTriangleCount(0);
            descriptors.push(triangles);
            continue;
        }
        triangles.setVertexBuffer(Some(g.vertex));
        // SAFETY: offsets are within the resolved title buffers the feed validated.
        unsafe {
            triangles.setVertexBufferOffset(g.vertex_offset);
        }
        triangles.setVertexStride(g.vertex_stride);
        triangles.setVertexFormat(MTLAttributeFormat(g.vertex_format as _));
        if let Some((tbuf, toff)) = g.transform {
            // SAFETY: 48-byte row-major 3x4 transform validated by feed.
            unsafe {
                triangles.setTransformationMatrixBuffer(Some(tbuf));
                triangles.setTransformationMatrixBufferOffset(toff);
            }
            triangles.setTransformationMatrixLayout(MTLMatrixLayout::RowMajor);
        }
        let tri_count = if g.index_count >= 3 && g.index_stride > 0 {
            triangles.setIndexBuffer(g.index.map(|(b, _)| b));
            if let Some((_, off)) = g.index {
                // SAFETY: index offset from PoolTable resolve.
                unsafe {
                    triangles.setIndexBufferOffset(off);
                }
            }
            triangles.setIndexType(match g.index_stride {
                4 => MTLIndexType::UInt32,
                _ => MTLIndexType::UInt16,
            });
            g.index_count / 3
        } else {
            g.vertex_count / 3
        };
        if tri_count == 0 {
            triangles.setTriangleCount(0);
            descriptors.push(triangles);
            continue;
        }
        non_empty += 1;
        triangles.setTriangleCount(tri_count as usize);
        descriptors.push(triangles);
    }
    if non_empty == 0 {
        return Err(Fallback::Empty);
    }
    let refs: Vec<&MTLAccelerationStructureGeometryDescriptor> = descriptors
        .iter()
        .map(|d| {
            let g: &MTLAccelerationStructureGeometryDescriptor = d;
            g
        })
        .collect();
    let desc = MTLPrimitiveAccelerationStructureDescriptor::new();
    desc.setGeometryDescriptors(Some(&NSArray::from_slice(&refs)));
    Ok((desc, descriptors))
}

/// Owned sanitized triangle geometry (buffers held until AS CB flush).
struct SanitizedGeom {
    vertex: SharedBuffer,
    vertex_offset: usize,
    vertex_stride: usize,
    vertex_count: u32,
    vertex_format: u32,
    index: Option<(SharedBuffer, usize)>,
    index_stride: u32,
    index_count: u32,
    opaque: bool,
}

impl SanitizedGeom {
    fn as_live<'a>(
        &'a self,
        transform: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
    ) -> LiveTriangleGeom<'a> {
        LiveTriangleGeom {
            vertex: &self.vertex,
            vertex_offset: self.vertex_offset,
            vertex_stride: self.vertex_stride,
            vertex_count: self.vertex_count,
            vertex_format: self.vertex_format,
            index: self.index.as_ref().map(|(b, o)| (&**b, *o)),
            index_stride: self.index_stride,
            index_count: self.index_count,
            transform,
            opaque: self.opaque,
        }
    }
}

fn needs_vf6_sanitize(g: &LiveTriangleGeom<'_>) -> bool {
    g.vertex_format == MTL_FLOAT3 && g.vertex_count > 0 && g.vertex_stride >= 12
}

/// Sanitize Float3 geometries onto pooled scratch buffers. Returns per-geometry
/// overrides (`None` = use the original title buffer). Caller must keep the
/// `SanitizedGeom` values alive while building live descriptors from them.
fn prepare_sanitized_overrides(
    cache: &mut BvhMetalCache,
    queue: &CommandQueue,
    geometries: &[LiveTriangleGeom<'_>],
    stable_indices: bool,
) -> Result<Vec<Option<SanitizedGeom>>, Fallback> {
    let mode = sanitize::mode();
    let mut overrides: Vec<Option<SanitizedGeom>> = (0..geometries.len()).map(|_| None).collect();
    // Skip already-finite CPU-decoded uploads (no sanitize compute / scratch).
    let any_need = geometries
        .iter()
        .any(|g| needs_vf6_sanitize(g) && !cache.is_decoded_vertex_buf(g.vertex));
    if mode == SanitizeMode::Off || !any_need {
        return Ok(overrides);
    }
    let dev = queue.device();
    if cache.ensure_sanitize(&dev).is_none() {
        return Ok(overrides);
    }
    // AS encoder cannot stay open alongside sanitize compute; BLAS ops stay queued.
    cache.end_pending_as_encoder();
    let _ = cache.pending_cb_for(queue)?;

    let mut jobs: Vec<(usize, sanitize::Job, SharedBuffer)> = Vec::new();
    for (i, g) in geometries.iter().enumerate() {
        if !needs_vf6_sanitize(g)
            || cache.is_decoded_vertex_buf(g.vertex)
            || mode == SanitizeMode::Count
        {
            continue;
        }
        let tri_count = if g.index_count >= 3 && g.index_stride > 0 {
            g.index_count / 3
        } else {
            g.vertex_count / 3
        };
        if tri_count == 0 {
            continue;
        }
        let index_kind = sanitize::IndexKind::from_stride(g.index_stride);
        let source = sanitize::Source {
            vertex_offset: g.vertex_offset as u64,
            vertex_stride: g.vertex_stride as u64,
            vertex_count: g.vertex_count,
            triangle_count: tri_count,
            index: index_kind,
            index_offset: g.index.map(|(_, o)| o as u64).unwrap_or(0),
        };
        let pass = cache.sanitize.as_mut().expect("ensured");
        let out_v = pass.take_out(&dev, source.out_vertex_bytes() as usize)?;
        let out_i = if index_kind != sanitize::IndexKind::None {
            Some(pass.take_out(&dev, source.out_index_bytes() as usize)?)
        } else {
            None
        };
        let (rec_buf, rec_off) = pass.take_record_offset(&dev)?;
        let flags = if stable_indices && index_kind != sanitize::IndexKind::None {
            sanitize::FLAG_STABLE_INDICES
        } else {
            0
        };
        let Ok(mut job) = source.job(rec_off, Some((0, 0)), sanitize::LIMIT, flags) else {
            continue;
        };
        job.out_vertex_bind = 0;
        job.out_index_bind = 0;
        job.params.out_vertex_skip = 0;
        job.params.out_index_skip = 0;
        overrides[i] = Some(SanitizedGeom {
            vertex: out_v,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: g.vertex_count,
            vertex_format: MTL_FLOAT3,
            index: out_i.map(|b| (b, 0)),
            index_stride: if index_kind == sanitize::IndexKind::None {
                0
            } else {
                g.index_stride
            },
            index_count: if index_kind == sanitize::IndexKind::None {
                0
            } else {
                tri_count * 3
            },
            opaque: g.opaque,
        });
        jobs.push((i, job, rec_buf));
    }

    if !jobs.is_empty() {
        encode_sanitize_jobs(cache, queue, geometries, &overrides, &jobs)?;
    }
    Ok(overrides)
}

fn live_geoms_with_overrides<'a>(
    geometries: &'a [LiveTriangleGeom<'a>],
    overrides: &'a [Option<SanitizedGeom>],
) -> Vec<LiveTriangleGeom<'a>> {
    geometries
        .iter()
        .enumerate()
        .map(|(i, g)| {
            if let Some(s) = overrides.get(i).and_then(|o| o.as_ref()) {
                s.as_live(g.transform)
            } else {
                LiveTriangleGeom {
                    vertex: g.vertex,
                    vertex_offset: g.vertex_offset,
                    vertex_stride: g.vertex_stride,
                    vertex_count: g.vertex_count,
                    vertex_format: g.vertex_format,
                    index: g.index,
                    index_stride: g.index_stride,
                    index_count: g.index_count,
                    transform: g.transform,
                    opaque: g.opaque,
                }
            }
        })
        .collect()
}

fn encode_sanitize_jobs(
    cache: &mut BvhMetalCache,
    queue: &CommandQueue,
    geometries: &[LiveTriangleGeom<'_>],
    overrides: &[Option<SanitizedGeom>],
    jobs: &[(usize, sanitize::Job, SharedBuffer)],
) -> Result<(), Fallback> {
    let (scan, write) = {
        let pass = cache.sanitize.as_ref().ok_or(Fallback::MetalBuildFailed)?;
        (pass.scan.clone(), pass.write.clone())
    };
    // Keep one compute encoder open across ~50 dynamic BLAS sanitizes; do not endEncoding yet.
    // Batch all `vf6_scan` dispatches before `vf6_write` so multi-geometry BLASes switch PSO twice
    // instead of 2*N times (each job has disjoint output + record slots).
    let mut hold_recs: Vec<Retained<AnyObject>> = Vec::with_capacity(jobs.len());
    {
        let encoder = cache.pending_compute_encoder_for(queue)?;
        for (pso, is_write) in [(&scan, false), (&write, true)] {
            encoder.setComputePipelineState(pso);
            for (geom_i, job, rec_buf) in jobs {
                let g = &geometries[*geom_i];
                let s = overrides[*geom_i].as_ref().expect("job has override");
                let params = job.params.bytes();
                // SAFETY: offsets within resolved title / staging buffers.
                unsafe {
                    encoder.setBuffer_offset_atIndex(
                        Some(g.vertex),
                        job.vertex_bind as usize,
                        sanitize::VERTICES_INDEX as usize,
                    );
                    let idx_buf = g.index.map(|(b, _)| b);
                    encoder.setBuffer_offset_atIndex(
                        idx_buf,
                        job.index_bind as usize,
                        sanitize::INDICES_INDEX as usize,
                    );
                    if is_write {
                        encoder.setBuffer_offset_atIndex(
                            Some(&s.vertex),
                            job.out_vertex_bind as usize,
                            sanitize::OUT_VERTICES_INDEX as usize,
                        );
                        encoder.setBuffer_offset_atIndex(
                            s.index.as_ref().map(|(b, _)| &**b),
                            job.out_index_bind as usize,
                            sanitize::OUT_INDICES_INDEX as usize,
                        );
                    } else {
                        encoder.setBuffer_offset_atIndex(
                            None,
                            0,
                            sanitize::OUT_VERTICES_INDEX as usize,
                        );
                        encoder.setBuffer_offset_atIndex(
                            None,
                            0,
                            sanitize::OUT_INDICES_INDEX as usize,
                        );
                    }
                    encoder.setBuffer_offset_atIndex(
                        Some(rec_buf),
                        job.record_bind as usize,
                        sanitize::RECORDS_INDEX as usize,
                    );
                    encoder.setBytes_length_atIndex(
                        NonNull::from(&params).cast(),
                        sanitize::PARAMS_BYTES,
                        sanitize::PARAMS_INDEX as usize,
                    );
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: job.groups[0] as usize,
                        height: job.groups[1] as usize,
                        depth: job.groups[2] as usize,
                    },
                    MTLSize {
                        width: sanitize::THREADS as usize,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        for (_, _, rec_buf) in jobs {
            // SAFETY: MTLBuffer is an NSObject subclass.
            hold_recs.push(unsafe { Retained::cast_unchecked(rec_buf.clone()) });
        }
    }
    cache.pending_hold.extend(hold_recs);
    Ok(())
}

fn hold_sanitized(cache: &mut BvhMetalCache, overrides: &[Option<SanitizedGeom>]) {
    for o in overrides.iter().flatten() {
        // SAFETY: MTLBuffer is an NSObject subclass.
        let v: Retained<AnyObject> = unsafe { Retained::cast_unchecked(o.vertex.clone()) };
        cache.pending_hold.push(v);
        if let Some((ref b, _)) = o.index {
            let i: Retained<AnyObject> = unsafe { Retained::cast_unchecked(b.clone()) };
            cache.pending_hold.push(i);
        }
    }
}

fn build_live_blas(
    cache: &mut BvhMetalCache,
    queue: &CommandQueue,
    geometries: &[LiveTriangleGeom<'_>],
    refittable: bool,
    reuse: Option<&AccelerationStructure>,
) -> Result<MetalBvh, Fallback> {
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return Err(Fallback::UnsupportedDevice);
    }
    let overrides = prepare_sanitized_overrides(cache, queue, geometries, refittable)?;
    hold_sanitized(cache, &overrides);
    let sanitized = live_geoms_with_overrides(geometries, &overrides);
    let (desc, _geom_hold) = live_blas_descriptor(&sanitized)?;
    let usage = if refittable {
        blas_refit_usage()
    } else {
        // Static world BLAS: optimize BVH layout for fast Apple9 ray traversal (metalx FAST_AS).
        MTLAccelerationStructureUsage::PreferFastIntersection
    };
    desc.setUsage(usage);
    let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
    let need = sizes.accelerationStructureSize;
    let build_scratch = sizes.buildScratchBufferSize.max(1);
    let structure = if let Some(existing) = reuse.filter(|s| s.size() >= need) {
        existing.clone()
    } else {
        // Static BLASes never grow: allocate exact `need` (not 1 MiB quantum) to save ~6 GiB!
        let cap = if refittable {
            quantize_cap(need, BLAS_REFIT_QUANTUM)
        } else {
            need.max(1)
        };
        dev.newAccelerationStructureWithSize(cap)
            .ok_or(Fallback::MetalBuildFailed)?
    };
    // SAFETY: descriptor is an NSObject subclass; retained until flush commits the CB.
    let hold: Retained<AnyObject> = unsafe { Retained::cast_unchecked(desc.clone()) };
    cache.encode_build(
        queue,
        &structure,
        &desc,
        hold,
        AsEncoderPhase::Blas,
        Some(build_scratch),
    )?;
    Ok(MetalBvh {
        structure,
        primitive_nodes: Vec::new(),
        bounds: ([0.0; 3], [0.0; 3]),
        root: 0,
        refittable,
    })
}

/// Refit (or rebuild) into the next slot of a 4-deep per-VA ring so `build_queue`
/// never overwrites a BLAS still read by an in-flight RTGI frame on the main queue.
fn update_live_blas(
    cache: &mut BvhMetalCache,
    queue: &CommandQueue,
    guest_va: u64,
    geometries: &[LiveTriangleGeom<'_>],
    existing: &Rc<MetalBvh>,
) -> Result<Rc<MetalBvh>, Fallback> {
    cache.clear_blas_alias(guest_va);
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return Err(Fallback::UnsupportedDevice);
    }
    let overrides = prepare_sanitized_overrides(cache, queue, geometries, true)?;
    hold_sanitized(cache, &overrides);
    let sanitized = live_geoms_with_overrides(geometries, &overrides);
    let (desc, _geom_hold) = live_blas_descriptor(&sanitized)?;
    let (cur_refit_count, prev_usage) = cache
        .blas_refit_pool
        .get(&guest_va)
        .map_or((0, None), |r| (r.refit_count, r.last_usage));
    let force_periodic_rebuild = should_force_blas_rebuild(cur_refit_count, blas_rebuild_cadence());
    let usage = if force_periodic_rebuild {
        // WinMac #187: periodically rebuild decayed refit trees with PreferFastIntersection | Refit.
        MTLAccelerationStructureUsage::Refit | MTLAccelerationStructureUsage::PreferFastIntersection
    } else if existing.refittable
        && let Some(u) = prev_usage
    {
        // Match the exact usage flags the source AS was built with for valid Metal refit.
        u
    } else {
        blas_refit_usage()
    };
    desc.setUsage(usage);
    let layout_hash = blas_geom_layout_hash(&sanitized, usage.bits() as usize);
    let cached = cache
        .blas_refit_pool
        .get(&guest_va)
        .and_then(|r| r.sizes_cache)
        .filter(|(h, _, _, _)| *h == layout_hash);
    let (need, refit_scratch, build_scratch) = if let Some((_, as_sz, refit_sc, build_sc)) = cached
    {
        (as_sz, refit_sc.max(1), build_sc.max(1))
    } else {
        let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
        let entry = (
            layout_hash,
            sizes.accelerationStructureSize,
            sizes.refitScratchBufferSize,
            sizes.buildScratchBufferSize,
        );
        cache.blas_refit_pool.entry(guest_va).or_default().sizes_cache = Some(entry);
        (entry.1, entry.2.max(1), entry.3.max(1))
    };
    let refit_frame = cache.frame_tick;
    let (slot, reused) = {
        let ring = cache.blas_refit_pool.entry(guest_va).or_default();
        ring.last_refit_frame = refit_frame;
        let slot = ring.next_slot();
        let s = ring.structures[slot]
            .as_ref()
            .filter(|s| s.size() >= need && !std::ptr::eq(Retained::as_ptr(s), Retained::as_ptr(&existing.structure)))
            .cloned();
        (slot, s)
    };
    let dest = if let Some(s) = reused {
        s
    } else {
        let cap = quantize_cap(need, BLAS_REFIT_QUANTUM);
        let s = dev
            .newAccelerationStructureWithSize(cap)
            .ok_or(Fallback::MetalBuildFailed)?;
        let replaced = {
            let ring = cache.blas_refit_pool.entry(guest_va).or_default();
            ring.structures[slot].replace(s.clone())
        };
        if let Some(old) = replaced {
            cache.retire_as(old);
        }
        s
    };
    let hold: Retained<AnyObject> = unsafe { Retained::cast_unchecked(desc.clone()) };
    let no_refit = {
        static NO_REFIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NO_REFIT.get_or_init(|| {
            std::env::var("BAREMETAL_HW_RT_NO_REFIT").ok().as_deref() == Some("1")
        })
    };
    if !no_refit
        && !force_periodic_rebuild
        && existing.refittable
        && existing.structure.size() >= need
    {
        // Retain source AS until the refit CB commits.
        let hold_src: Retained<AnyObject> =
            unsafe { Retained::cast_unchecked(existing.structure.clone()) };
        cache.encode_refit(
            queue,
            &existing.structure,
            &dest,
            &desc,
            hold,
            AsEncoderPhase::Blas,
            Some(refit_scratch),
        )?;
        cache.pending_hold.push(hold_src);
        let ring = cache.blas_refit_pool.entry(guest_va).or_default();
        ring.refit_count = cur_refit_count.saturating_add(1);
        ring.last_usage = Some(usage);
        cache.blas_refit_ops = cache.blas_refit_ops.wrapping_add(1);
    } else {
        cache.encode_build(
            queue,
            &dest,
            &desc,
            hold,
            AsEncoderPhase::Blas,
            Some(build_scratch),
        )?;
        let ring = cache.blas_refit_pool.entry(guest_va).or_default();
        ring.refit_count = 0;
        ring.last_usage = Some(usage);
        if force_periodic_rebuild {
            cache.blas_periodic_rebuilt = cache.blas_periodic_rebuilt.wrapping_add(1);
        }
    }
    Ok(Rc::new(MetalBvh {
        structure: dest,
        primitive_nodes: Vec::new(),
        bounds: ([0.0; 3], [0.0; 3]),
        root: 0,
        refittable: true,
    }))
}

fn write_instance_records(
    buf: &ProtocolObject<dyn MTLBuffer>,
    records: &[MTLAccelerationStructureUserIDInstanceDescriptor],
) {
    let nbytes = std::mem::size_of_val(records);
    // SAFETY: shared buffer sized for `records`; exclusive CPU write before encode.
    unsafe {
        std::ptr::copy_nonoverlapping(
            records.as_ptr().cast::<u8>(),
            buf.contents().as_ptr().cast::<u8>(),
            nbytes.min(buf.length()),
        );
    }
}

/// Build Metal instance descriptors into reused `records`/`indices`/`child_vas` scratch + unique
/// BLAS children (1:1 ordinal with guest instances).
fn collect_live_tlas_records_into<'a>(
    instances: &[LiveInstance],
    resolve: impl Fn(usize) -> Option<&'a MetalBvh>,
    records: &mut Vec<MTLAccelerationStructureUserIDInstanceDescriptor>,
    indices: &mut HashMap<u64, u32>,
    child_vas: &mut Vec<u64>,
) -> Result<Vec<AccelerationStructure>, Fallback> {
    indices.clear();
    records.clear();
    records.reserve(instances.len());
    child_vas.clear();
    let mut children = Vec::with_capacity(instances.len().min(512));
    for (i, inst) in instances.iter().enumerate() {
        let child = resolve(i);
        if let Some(child) = child {
            let index = *indices.entry(inst.blas_va).or_insert_with(|| {
                let index = children.len() as u32;
                children.push(child.structure.clone());
                child_vas.push(inst.blas_va);
                index
            });
            if let Ok(rec) = live_instance_record(inst, index) {
                records.push(rec);
                continue;
            }
        }
        // Keep 1-to-1 Metal instance ordinal == VRT1 instance node index with a masked-out slot.
        records.push(MTLAccelerationStructureUserIDInstanceDescriptor {
            transformationMatrix: MTLPackedFloat4x3 {
                columns: [MTLPackedFloat3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                }; 4],
            },
            options: MTLAccelerationStructureInstanceOptions::None,
            mask: 0,
            intersectionFunctionTableOffset: 0,
            accelerationStructureIndex: 0,
            userID: inst.instance_id,
        });
    }
    if children.is_empty() {
        return Err(Fallback::Empty);
    }
    Ok(children)
}

#[cfg(test)]
#[allow(dead_code)]
fn collect_live_tlas_records<'a>(
    instances: &[LiveInstance],
    resolve: impl Fn(usize) -> Option<&'a MetalBvh>,
) -> Result<
    (
        Vec<MTLAccelerationStructureUserIDInstanceDescriptor>,
        Vec<AccelerationStructure>,
    ),
    Fallback,
> {
    let mut records = Vec::with_capacity(instances.len());
    let mut indices = HashMap::default();
    let mut child_vas = Vec::new();
    let children = collect_live_tlas_records_into(
        instances,
        resolve,
        &mut records,
        &mut indices,
        &mut child_vas,
    )?;
    Ok((records, children))
}

fn build_live_tlas_from_records(
    cache: &mut BvhMetalCache,
    queue: &CommandQueue,
    guest_va: u64,
    mut records: Vec<MTLAccelerationStructureUserIDInstanceDescriptor>,
    children: Vec<AccelerationStructure>,
    mut child_vas: Vec<u64>,
) -> Result<MetalTlas, Fallback> {
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        cache.tlas_records_scratch = records;
        cache.tlas_child_vas_scratch = child_vas;
        return Err(Fallback::UnsupportedDevice);
    }
    if children.is_empty() {
        cache.tlas_records_scratch = records;
        cache.tlas_child_vas_scratch = child_vas;
        return Err(Fallback::Empty);
    }
    let cadence = tlas_refit_cadence();
    let need_buf = std::mem::size_of_val(records.as_slice()).max(1);
    let (slot, reused_buf, reused_as, prev_refit_count, prev_inst_count, prev_topo_hash, prev_source) = {
        let ring = cache.tlas_pool.entry(guest_va).or_default();
        let slot = ring.next_slot();
        let buf = ring.instance_bufs[slot]
            .as_ref()
            .filter(|b| b.length() >= need_buf)
            .cloned();
        let structure = ring.structures[slot].clone();
        (
            slot,
            buf,
            structure,
            ring.refit_count,
            ring.last_instance_count,
            ring.last_topology_hash,
            ring.last_refittable.clone(),
        )
    };
    let record_count = records.len();
    let topology_hash = if cadence >= 2 {
        tlas_refit_topology_hash(&records, &children, &child_vas)
    } else {
        0
    };
    let buf = if let Some(existing) = reused_buf {
        write_instance_records(&existing, &records);
        existing
    } else {
        // Quantized length so instance-count jitter never reallocates the ring slot.
        let cap = quantize_cap(need_buf, TLAS_BUF_QUANTUM);
        let buf = match dev
            .newBufferWithLength_options(cap, MTLResourceOptions::StorageModeShared)
        {
            Some(b) => b,
            None => {
                cache.tlas_records_scratch = records;
                cache.tlas_child_vas_scratch = child_vas;
                return Err(Fallback::MetalBuildFailed);
            }
        };
        write_instance_records(&buf, &records);
        let ring = cache.tlas_pool.entry(guest_va).or_default();
        ring.buf_sizes[slot] = buf.length();
        ring.instance_bufs[slot] = Some(buf.clone());
        buf
    };
    cache.tlas_records_scratch = std::mem::take(&mut records);
    child_vas.clear();
    cache.tlas_child_vas_scratch = child_vas;
    let desc = MTLInstanceAccelerationStructureDescriptor::new();
    desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
    desc.setInstanceDescriptorBuffer(Some(&buf));
    desc.setInstanceCount(record_count);
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&children)));
    // PreferFastIntersection: PreferFastBuild inflates large-TLAS RTGI traversal (+15..25 ms/f).
    // When BAREMETAL_METAL_RT_TOP_REFIT=N (>=2), add Refit usage so frames 1..N-1 can refit
    // into the ring pool; when off (0), keep exact tlas_usage() no-op.
    let usage = if cadence >= 2 {
        tlas_usage() | MTLAccelerationStructureUsage::Refit
    } else {
        tlas_usage()
    };
    desc.setUsage(usage);
    let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
    let need_as = sizes.accelerationStructureSize;
    let build_scratch = sizes.buildScratchBufferSize.max(1);
    let refit_scratch_raw = sizes.refitScratchBufferSize;
    let structure = if let Some(existing) = reused_as.filter(|s| {
        s.size() >= need_as
            && prev_source
                .as_ref()
                .is_none_or(|src| !std::ptr::eq(Retained::as_ptr(s), Retained::as_ptr(src)))
    }) {
        existing
    } else {
        let cap = quantize_cap(need_as, AS_SIZE_QUANTUM);
        let structure = dev
            .newAccelerationStructureWithSize(cap)
            .ok_or(Fallback::MetalBuildFailed)?;
        let replaced = {
            let ring = cache.tlas_pool.entry(guest_va).or_default();
            ring.as_sizes[slot] = structure.size();
            ring.structures[slot].replace(structure.clone())
        };
        if let Some(old) = replaced {
            cache.retire_as(old);
        }
        structure
    };
    // SAFETY: buffer + descriptor are NSObject subclasses; retained until flush.
    let hold_buf: Retained<AnyObject> = unsafe { Retained::cast_unchecked(buf) };
    let hold_desc: Retained<AnyObject> = unsafe { Retained::cast_unchecked(desc.clone()) };
    let sizes_ok = need_as > 0
        && structure.size() >= need_as
        && prev_source.as_ref().is_some_and(|src| {
            src.size() >= need_as
                && !std::ptr::eq(Retained::as_ptr(src), Retained::as_ptr(&structure))
        });
    let do_refit = should_refit_tlas(
        cadence,
        prev_refit_count,
        prev_source.is_some(),
        record_count == prev_inst_count,
        topology_hash == prev_topo_hash,
        sizes_ok,
    );
    if do_refit {
        let src = prev_source.expect("checked in should_refit_tlas");
        // SAFETY: source AS retained until the refit CB commits.
        let hold_src: Retained<AnyObject> = unsafe { Retained::cast_unchecked(src.clone()) };
        // Apple9 returns `refitScratchBufferSize == 0` for TLAS refit (in-place/no-scratch kernel);
        // clamp to >= 1 byte so the scratch buffer binding remains valid while honoring larger sizes.
        cache.encode_refit(
            queue,
            &src,
            &structure,
            &desc,
            hold_desc,
            AsEncoderPhase::Tlas,
            Some(refit_scratch_raw.max(1)),
        )?;
        cache.pending_hold.push(hold_src);
        cache.pending_hold.push(hold_buf);
        let ring = cache.tlas_pool.entry(guest_va).or_default();
        ring.refit_count = prev_refit_count.saturating_add(1);
        ring.last_refittable = Some(structure.clone());
        cache.tlas_refitted = cache.tlas_refitted.wrapping_add(1);
    } else {
        cache.encode_build(
            queue,
            &structure,
            &desc,
            hold_desc,
            AsEncoderPhase::Tlas,
            Some(build_scratch),
        )?;
        cache.pending_hold.push(hold_buf);
        let ring = cache.tlas_pool.entry(guest_va).or_default();
        ring.refit_count = 0;
        ring.last_instance_count = record_count;
        ring.last_topology_hash = topology_hash;
        ring.last_refittable = (cadence >= 2).then(|| structure.clone());
        cache.tlas_rebuilt = cache.tlas_rebuilt.wrapping_add(1);
    }
    Ok(MetalTlas {
        structure,
        // Length is the live instance count for feed diagnostics.
        instance_nodes: vec![0; record_count],
        children,
    })
}

fn live_instance_record(
    inst: &LiveInstance,
    acceleration_index: u32,
) -> Result<MTLAccelerationStructureUserIDInstanceDescriptor, Fallback> {
    let options = map_live_instance_options(inst.flags, hw_rt_force_opaque());
    let finite = inst.transform.iter().flatten().all(|v| v.is_finite());
    let (transform, mask) = if finite {
        (&inst.transform, u32::from(inst.mask))
    } else {
        // Metal's TLAS builder reads the matrix regardless of mask; replace NaN/Inf with
        // identity and mask=0 so no ray hits it and the BVH stays finite (matches metalx).
        const IDENTITY: [[f32; 4]; 3] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        (&IDENTITY, 0u32)
    };
    Ok(MTLAccelerationStructureUserIDInstanceDescriptor {
        transformationMatrix: MTLPackedFloat4x3 {
            columns: std::array::from_fn(|i| MTLPackedFloat3 {
                x: transform[0][i],
                y: transform[1][i],
                z: transform[2][i],
            }),
        },
        options,
        mask,
        intersectionFunctionTableOffset: 0,
        accelerationStructureIndex: acceleration_index,
        userID: inst.instance_id,
    })
}

fn empty_tlas(queue: &CommandQueue) -> Result<MetalTlas, Fallback> {
    objc2::rc::autoreleasepool(|_| {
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
fn resource_id_public(id: MTLResourceID) -> u64 {
    // SAFETY: MTLResourceID is one u64 (`Encode`d as such).
    unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
}

#[cfg(test)]
fn resource_id(id: MTLResourceID) -> u64 {
    resource_id_public(id)
}

#[cfg(test)]
mod compact_drain_cadence_tests {
    use super::{
        BLAS_COMPACT_BUDGET_PER_DRAIN_DEFAULT, BLAS_COMPACT_MAX_COUNT_PER_DRAIN_DEFAULT,
        parse_blas_compact_budget_bytes, parse_blas_compact_max_count,
        should_drain_compactions_on_tlas_miss, should_stop_compact_drain,
    };

    #[test]
    fn new_tlas_va_always_drains_rebuilds_follow_cadence() {
        assert!(should_drain_compactions_on_tlas_miss(true, 1, 4));
        assert!(should_drain_compactions_on_tlas_miss(true, 3, 4));
        assert!(!should_drain_compactions_on_tlas_miss(false, 1, 4));
        assert!(!should_drain_compactions_on_tlas_miss(false, 2, 4));
        assert!(!should_drain_compactions_on_tlas_miss(false, 3, 4));
        assert!(should_drain_compactions_on_tlas_miss(false, 4, 4));
        assert!(should_drain_compactions_on_tlas_miss(false, 8, 4));
        assert!(!should_drain_compactions_on_tlas_miss(false, 5, 0));
        assert!(should_drain_compactions_on_tlas_miss(false, 1, 1));
        assert!(should_drain_compactions_on_tlas_miss(false, 7, 1));
    }

    #[test]
    fn compact_drain_throttles_by_both_count_and_byte_budget() {
        assert_eq!(parse_blas_compact_budget_bytes(None), BLAS_COMPACT_BUDGET_PER_DRAIN_DEFAULT);
        assert_eq!(parse_blas_compact_budget_bytes(Some("0")), BLAS_COMPACT_BUDGET_PER_DRAIN_DEFAULT);
        assert_eq!(parse_blas_compact_budget_bytes(Some("8")), 8 * 1024 * 1024);
        assert_eq!(parse_blas_compact_max_count(None), BLAS_COMPACT_MAX_COUNT_PER_DRAIN_DEFAULT);
        assert_eq!(parse_blas_compact_max_count(Some("0")), BLAS_COMPACT_MAX_COUNT_PER_DRAIN_DEFAULT);
        assert_eq!(parse_blas_compact_max_count(Some("64")), 64);

        // First giant BLAS is always allowed even if > byte budget.
        assert!(!should_stop_compact_drain(0, 0, 10 << 20, 32, 4 << 20));
        // Second BLAS exceeding byte budget stops.
        assert!(should_stop_compact_drain(1, 3 << 20, 2 << 20, 32, 4 << 20));
        // Reaching count cap stops even when well below byte budget.
        assert!(!should_stop_compact_drain(31, 512 << 10, 16 << 10, 32, 4 << 20));
        assert!(should_stop_compact_drain(32, 512 << 10, 16 << 10, 32, 4 << 20));
    }
}

#[cfg(test)]
mod tlas_metal_fingerprint_tests {
    use super::*;

    fn sample_record(
        tx: f32,
        index: u32,
        user_id: u32,
        mask: u32,
    ) -> MTLAccelerationStructureUserIDInstanceDescriptor {
        MTLAccelerationStructureUserIDInstanceDescriptor {
            transformationMatrix: MTLPackedFloat4x3 {
                columns: [
                    MTLPackedFloat3 {
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    MTLPackedFloat3 {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    },
                    MTLPackedFloat3 {
                        x: 0.0,
                        y: 0.0,
                        z: 1.0,
                    },
                    MTLPackedFloat3 {
                        x: tx,
                        y: 0.0,
                        z: 0.0,
                    },
                ],
            },
            options: MTLAccelerationStructureInstanceOptions::None,
            mask,
            intersectionFunctionTableOffset: 0,
            accelerationStructureIndex: index,
            userID: user_id,
        }
    }

    #[test]
    fn fingerprint_matches_identical_inputs_differs_on_desc_gen_or_rid() {
        let a = [sample_record(0.0, 0, 1, 0xff)];
        let b = [sample_record(0.0, 0, 1, 0xff)];
        let rids = [0xABCDu64];
        let gens = [7u64];
        let base = tlas_metal_fingerprint(&a, &rids, &gens);
        assert_eq!(base, tlas_metal_fingerprint(&b, &rids, &gens));
        assert_ne!(
            base,
            tlas_metal_fingerprint(&[sample_record(1.0, 0, 1, 0xff)], &rids, &gens)
        );
        assert_ne!(
            base,
            tlas_metal_fingerprint(&a, &[0xABCE], &gens),
            "child AS resource id must be part of the fingerprint"
        );
        assert_ne!(
            base,
            tlas_metal_fingerprint(&a, &rids, &[8]),
            "BLAS generation must be part of the fingerprint"
        );
        assert_ne!(
            base,
            tlas_metal_fingerprint(&a, &rids, &[7, 7]),
            "BLAS generation length must be part of the fingerprint"
        );
    }

    #[test]
    fn default_usage_flags_prefer_fast_trace_static_and_fast_build_refit_dynamic() {
        // Static BLAS / default TLAS: PreferFastIntersection (fast Apple9 ray traversal).
        assert_eq!(
            tlas_usage(),
            MTLAccelerationStructureUsage::PreferFastIntersection
        );
        // Dynamic BLAS default: PreferFastBuild | Refit (fast per-frame refit).
        assert_eq!(
            blas_refit_usage(),
            MTLAccelerationStructureUsage::Refit | MTLAccelerationStructureUsage::PreferFastBuild
        );
    }
}

#[cfg(test)]
mod blas_geom_layout_hash_tests {
    use super::*;

    fn sample_geom<'a>(
        vertex: &'a ProtocolObject<dyn MTLBuffer>,
        vertex_offset: usize,
        index: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
        transform: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
        vertex_count: u32,
        index_count: u32,
        vertex_format: u32,
        opaque: bool,
    ) -> LiveTriangleGeom<'a> {
        LiveTriangleGeom {
            vertex,
            vertex_offset,
            vertex_stride: 12,
            vertex_count,
            vertex_format,
            index,
            index_stride: 4,
            index_count,
            transform,
            opaque,
        }
    }

    #[test]
    fn layout_hash_matches_identical_layouts_differs_on_fields() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let dev = &metal.dev;
        let verts_a = upload(dev, &[[0f32; 3]; 3]).expect("verts_a");
        let verts_b = upload(dev, &[[1f32; 3]; 3]).expect("verts_b");
        let idx_a = upload(dev, &[0u32, 1, 2]).expect("idx_a");
        let idx_b = upload(dev, &[2u32, 1, 0]).expect("idx_b");
        let xform = upload(dev, &[0f32; 12]).expect("xform");

        let mk = |vertex_count, index_count, vertex_format, opaque, with_xform| {
            sample_geom(
                &verts_a,
                0,
                Some((&idx_a, 0)),
                if with_xform {
                    Some((&xform, 0))
                } else {
                    None
                },
                vertex_count,
                index_count,
                vertex_format,
                opaque,
            )
        };
        let base = mk(3, 3, MTL_FLOAT3, true, false);
        // Different buffers/offsets must not affect the layout hash.
        let same_layout = sample_geom(
            &verts_b,
            64,
            Some((&idx_b, 16)),
            None,
            3,
            3,
            MTL_FLOAT3,
            true,
        );
        let usage = 1usize;
        let base_hash = blas_geom_layout_hash(std::slice::from_ref(&base), usage);
        assert_eq!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&same_layout), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&mk(6, 3, MTL_FLOAT3, true, false)), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&mk(3, 6, MTL_FLOAT3, true, false)), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&mk(3, 3, 31, true, false)), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&mk(3, 3, MTL_FLOAT3, false, false)), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&mk(3, 3, MTL_FLOAT3, true, true)), usage)
        );
        assert_ne!(
            base_hash,
            blas_geom_layout_hash(std::slice::from_ref(&base), usage + 1)
        );
    }
}

#[cfg(test)]
mod hw_rt_force_opaque {
    use super::*;

    #[test]
    fn mapping_sets_opaque_when_neither_flag_and_preserves_non_opaque() {
        let forced = map_live_instance_options(0, true);
        assert!(forced.contains(MTLAccelerationStructureInstanceOptions::Opaque));
        assert!(!forced.contains(MTLAccelerationStructureInstanceOptions::NonOpaque));

        let off = map_live_instance_options(0, false);
        assert!(!off.contains(MTLAccelerationStructureInstanceOptions::Opaque));
        assert!(!off.contains(MTLAccelerationStructureInstanceOptions::NonOpaque));

        let non_opaque_bits = MTLAccelerationStructureInstanceOptions::NonOpaque.bits() as u8;
        let preserved = map_live_instance_options(non_opaque_bits, true);
        assert!(preserved.contains(MTLAccelerationStructureInstanceOptions::NonOpaque));
        assert!(!preserved.contains(MTLAccelerationStructureInstanceOptions::Opaque));

        let opaque_bits = MTLAccelerationStructureInstanceOptions::Opaque.bits() as u8;
        let already = map_live_instance_options(opaque_bits, true);
        assert!(already.contains(MTLAccelerationStructureInstanceOptions::Opaque));

        // Feed-side FAR/STATIC opacity clears NonOpaque then sets Opaque (0x4); Metal must honour it.
        assert_eq!(opaque_bits, 0x4);
        assert_eq!(non_opaque_bits, 0x8);
        let feed_forced = map_live_instance_options(0x4, false);
        assert!(feed_forced.contains(MTLAccelerationStructureInstanceOptions::Opaque));
        assert!(!feed_forced.contains(MTLAccelerationStructureInstanceOptions::NonOpaque));
        let both_cleared_to_opaque = map_live_instance_options(0x4, false); // after (flags & !0x8) | 0x4
        assert!(both_cleared_to_opaque.contains(MTLAccelerationStructureInstanceOptions::Opaque));
    }

    /// Prove Apple9 accepts `Refit | PreferFastIntersection` on a live BLAS build.
    #[test]
    fn apple9_accepts_refit_prefer_fast_intersection() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.dev.newCommandQueue().unwrap();
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let buf = upload(&dev, &verts).expect("vertex buffer");
        let triangles = MTLAccelerationStructureTriangleGeometryDescriptor::new();
        triangles.setVertexBuffer(Some(&buf));
        triangles.setVertexStride(12);
        triangles.setVertexFormat(MTLAttributeFormat::Float3);
        triangles.setTriangleCount(1);
        triangles.setOpaque(true);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::new();
        let geom: &MTLAccelerationStructureGeometryDescriptor = &triangles;
        desc.setGeometryDescriptors(Some(&NSArray::from_slice(&[geom])));
        desc.setUsage(
            MTLAccelerationStructureUsage::Refit
                | MTLAccelerationStructureUsage::PreferFastIntersection,
        );
        let structure = finish(&queue, &dev, &desc).expect("Apple9 Refit|PreferFastIntersection");
        assert!(structure.size() > 0);
    }
}

// Module name sorts early so sanitize OnceLock is armed before other HW-RT GPU tests.
#[cfg(test)]
mod a_sanitize_blas_batch_encoder {
    use super::*;

    fn identity_instance(id: u32, blas_va: u64, tx: f32) -> LiveInstance {
        LiveInstance {
            blas_va,
            transform: [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: id,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
        }
    }

    /// Multiple sanitized BLAS refits share one compute encoder + one Blas AS encoder; TLAS follows.
    #[test]
    fn sanitized_blas_refits_batch_compute_then_blas_then_tlas() {
        crate::rt_gpu_sanitize::arm_mode_for_test(crate::rt_gpu_sanitize::Mode::Fix);
        // SAFETY: test-only process-global env for sync build / flush ordering asserts.
        unsafe {
            std::env::set_var("BAREMETAL_HW_RT_SYNC_BUILD", "1");
        }

        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            crate::rt_gpu_sanitize::disarm_mode_for_test();
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            crate::rt_gpu_sanitize::disarm_mode_for_test();
            return;
        }

        const N: usize = 4;
        let mut vbufs = Vec::with_capacity(N);
        let mut ibufs = Vec::with_capacity(N);
        for i in 0..N {
            let x = i as f32 * 2.0;
            let verts: [[f32; 3]; 3] = [
                [x, 0.0, 0.0],
                [x + 1.0, 0.0, 0.0],
                [x, 1.0, 0.0],
            ];
            let indices: [u32; 3] = [0, 1, 2];
            vbufs.push(upload(&dev, &verts).expect("verts"));
            ibufs.push(upload(&dev, &indices).expect("indices"));
        }

        // Seed refittable BLASes + TLAS, then flush so the next frame only batches refits.
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            for i in 0..N {
                let geom = LiveTriangleGeom {
                    vertex: &vbufs[i],
                    vertex_offset: 0,
                    vertex_stride: 12,
                    vertex_count: 3,
                    vertex_format: MTL_FLOAT3,
                    index: Some((&ibufs[i], 0)),
                    index_stride: 4,
                    index_count: 3,
                    transform: None,
                    opaque: true,
                };
                cache
                    .ensure_blas(
                        &queue,
                        0xB100 + i as u64,
                        1,
                        &[geom],
                        0x51C0 + i as u64,
                        false,
                        true,
                    )
                    .expect("initial sanitized BLAS");
            }
            let instances: Vec<LiveInstance> = (0..N)
                .map(|i| identity_instance(10 + i as u32, 0xB100 + i as u64, 0.0))
                .collect();
            let _ = cache
                .ensure_tlas(&queue, 0xC100, 1, &instances)
                .expect("seed TLAS");
            cache.flush_pending_builds();
        }

        // Per-frame path: N sanitized refits must share one compute encoder + queue BLAS ops.
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            for i in 0..N {
                let x = i as f32 * 2.0 + 0.25;
                let verts: [[f32; 3]; 3] = [
                    [x, 0.0, 0.0],
                    [x + 1.0, 0.0, 0.0],
                    [x, 1.0, 0.0],
                ];
                // SAFETY: shared upload buffer; CPU write before AS encode.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        verts.as_ptr().cast::<u8>(),
                        vbufs[i].contents().as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&verts),
                    );
                }
                let geom = LiveTriangleGeom {
                    vertex: &vbufs[i],
                    vertex_offset: 0,
                    vertex_stride: 12,
                    vertex_count: 3,
                    vertex_format: MTL_FLOAT3,
                    index: Some((&ibufs[i], 0)),
                    index_stride: 4,
                    index_count: 3,
                    transform: None,
                    opaque: true,
                };
                cache
                    .ensure_blas(
                        &queue,
                        0xB100 + i as u64,
                        2,
                        &[geom],
                        0x51C0 + i as u64,
                        true,
                        true,
                    )
                    .expect("sanitized BLAS refit");
            }
            assert!(
                cache.pending_compute_encoder.is_some(),
                "sanitize compute encoder must stay open across BLAS refit batch"
            );
            assert_eq!(
                cache.pending_blas_ops.len(),
                N,
                "each sanitized BLAS refit must queue into pending_blas_ops"
            );
            assert!(
                cache.pending_encoder.is_none(),
                "BLAS AS encoder must not open while sanitize compute is batching"
            );

            let instances: Vec<LiveInstance> = (0..N)
                .map(|i| identity_instance(10 + i as u32, 0xB100 + i as u64, 0.0))
                .collect();
            let _tlas = cache
                .ensure_tlas(&queue, 0xC100, 2, &instances)
                .expect("batched TLAS after sanitized BLAS refits");

            // Drain order: compute ended → BLAS AS drained → TLAS phase open.
            assert!(
                cache.pending_compute_encoder.is_none(),
                "TLAS must end pending_compute_encoder first"
            );
            assert!(
                cache.pending_blas_ops.is_empty(),
                "TLAS must drain pending_blas_ops into one Blas AS encoder"
            );
            assert_eq!(
                cache.pending_encoder_phase,
                Some(AsEncoderPhase::Tlas),
                "after BLAS drain, TLAS must open its own AS encoder phase"
            );
            assert!(cache.has_pending_builds() && cache.has_pending_as_encoder());
            cache.flush_pending_builds();
            assert!(cache.pending_compute_encoder.is_none());
            assert!(cache.pending_blas_ops.is_empty());
            assert!(!cache.has_pending_builds());
        }

        // RayQuery must hit valid geometry after Compute → BLAS → TLAS flush.
        let (bound, children) = {
            let cache = metal.bvh_metal.borrow();
            let key = cache.latest_top.expect("latest TLAS");
            let tlas = cache.top.get(&key).expect("tlas");
            (tlas.structure.clone(), tlas.children.clone())
        };
        let shader = NSString::from_str(
            r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void batch_probe(instance_acceleration_structure accel [[buffer(0)]],
                        device uint *out [[buffer(1)]],
                        uint id [[thread_position_in_grid]]) {
    // Nudged triangles sit at x = i*2+0.25 .. i*2+1.25; probe centers.
    float xs[4] = {0.5f, 2.5f, 4.5f, 6.5f};
    ray r;
    r.origin = float3(xs[id], 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[id] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
}
"#,
        );
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(&shader, None)
            .unwrap();
        let function = lib
            .newFunctionWithName(&NSString::from_str("batch_probe"))
            .unwrap();
        let pso = metal
            .dev
            .newComputePipelineStateWithFunction_error(&function)
            .unwrap();
        let out = metal
            .dev
            .newBufferWithLength_options(N * 4, MTLResourceOptions::StorageModeShared)
            .unwrap();
        {
            let cb = queue.commandBuffer().unwrap();
            if let Some((event, value)) = metal.hw_rt_sync_event() {
                if value > 0 {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
                }
            }
            let encoder = cb.computeCommandEncoder().unwrap();
            encoder.setComputePipelineState(&pso);
            // SAFETY: bindings match the kernel.
            unsafe {
                encoder.setAccelerationStructure_atBufferIndex(Some(&bound), 0);
                encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
            }
            for child in &children {
                encoder.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
            }
            encoder.useResource_usage(ProtocolObject::from_ref(&*bound), MTLResourceUsage::Read);
            let size = MTLSize {
                width: N,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreads_threadsPerThreadgroup(size, size);
            encoder.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(
                cb.status(),
                MTLCommandBufferStatus::Completed,
                "{:?}",
                cb.error()
            );
        }
        // SAFETY: GPU finished; N u32 hit ids.
        let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), N) };
        for (i, &id) in words.iter().enumerate() {
            assert_eq!(id, 10 + i as u32, "RayQuery must hit sanitized BLAS instance {i}");
        }

        crate::rt_gpu_sanitize::disarm_mode_for_test();
    }
}

#[cfg(test)]
mod as_encoder_phase_tests {
    use super::*;

    #[test]
    fn phase_state_machine_splits_only_on_blas_tlas_transitions() {
        let mut cache = BvhMetalCache::default();
        assert_eq!(cache.pending_encoder_phase, None);

        // BLAS → BLAS: no split
        assert!(!cache.begin_as_encoder_phase(AsEncoderPhase::Blas));
        assert_eq!(cache.pending_encoder_phase, Some(AsEncoderPhase::Blas));
        assert!(!cache.begin_as_encoder_phase(AsEncoderPhase::Blas));
        assert_eq!(cache.pending_encoder_phase, Some(AsEncoderPhase::Blas));

        // BLAS → TLAS: splits
        assert!(cache.begin_as_encoder_phase(AsEncoderPhase::Tlas));
        assert_eq!(cache.pending_encoder_phase, Some(AsEncoderPhase::Tlas));

        // TLAS → TLAS: no split
        assert!(!cache.begin_as_encoder_phase(AsEncoderPhase::Tlas));
        assert_eq!(cache.pending_encoder_phase, Some(AsEncoderPhase::Tlas));

        // TLAS → BLAS: splits
        assert!(cache.begin_as_encoder_phase(AsEncoderPhase::Blas));
        assert_eq!(cache.pending_encoder_phase, Some(AsEncoderPhase::Blas));

        cache.flush_pending_builds();
        assert_eq!(cache.pending_encoder_phase, None);

        assert!(!cache.begin_as_encoder_phase(AsEncoderPhase::Tlas));
        cache.end_pending_as_encoder();
        assert_eq!(cache.pending_encoder_phase, None);
    }
}

// Module name sorts before `hw_rt_*` so this GPU test locks the OnceLock ON first.
#[cfg(test)]
mod a_rt_scratch_per_job {
    use super::*;

    #[test]
    fn plan_scratch_offset_aligns_and_caps() {
        assert_eq!(plan_scratch_offset(0, 1, SCRATCH_PER_JOB_CAP), (0, 256));
        assert_eq!(plan_scratch_offset(0, 256, SCRATCH_PER_JOB_CAP), (0, 256));
        assert_eq!(plan_scratch_offset(0, 257, SCRATCH_PER_JOB_CAP), (0, 512));

        let mut cursor = 0usize;
        let mut prev_end = 0usize;
        for needed in [100usize, 400, 1024, 4096, 1] {
            let (off, next) = plan_scratch_offset(cursor, needed, SCRATCH_PER_JOB_CAP);
            assert_eq!(off % SCRATCH_ALIGN, 0);
            assert!(off >= prev_end || off == 0);
            assert!(next > off || (off == 0 && next >= SCRATCH_ALIGN));
            let aligned = needed.max(1).div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN;
            assert_eq!(next - off, aligned);
            prev_end = next;
            cursor = next;
        }

        let near_cap = SCRATCH_PER_JOB_CAP - 128;
        let (off, next) = plan_scratch_offset(near_cap, 256, SCRATCH_PER_JOB_CAP);
        assert_eq!((off, next), (0, 256));

        let (off, next) = plan_scratch_offset(SCRATCH_PER_JOB_CAP, 1024, SCRATCH_PER_JOB_CAP);
        assert_eq!((off, next), (0, 1024));
    }

    #[test]
    fn batched_builds_with_per_job_scratch_are_valid() {
        // Lock the opt-in before any other encode_build in this process reads the OnceLock.
        // SAFETY: test-only; process-global env for A/B of the scratch-per-job path.
        unsafe {
            std::env::set_var("BAREMETAL_METAL_RT_SCRATCH_PER_JOB", "1");
            std::env::set_var("BAREMETAL_HW_RT_SYNC_BUILD", "1");
        }
        assert!(
            rt_scratch_per_job_enabled(),
            "RT_SCRATCH_PER_JOB must be ON for this GPU test"
        );

        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }

        const N: usize = 8;
        let mut vbufs = Vec::with_capacity(N);
        for i in 0..N {
            let x = i as f32;
            let verts: [[f32; 3]; 3] = [
                [x, 0.0, 0.0],
                [x + 1.0, 0.0, 0.0],
                [x, 1.0, 0.0],
            ];
            vbufs.push(upload(&dev, &verts).expect("verts"));
        }

        let sizes = {
            let mut cache = metal.bvh_metal.borrow_mut();
            let mut sizes = Vec::with_capacity(N);
            for (i, vbuf) in vbufs.iter().enumerate() {
                let geom = LiveTriangleGeom {
                    vertex: vbuf,
                    vertex_offset: 0,
                    vertex_stride: 12,
                    vertex_count: 3,
                    vertex_format: MTL_FLOAT3,
                    index: None,
                    index_stride: 0,
                    index_count: 0,
                    transform: None,
                    opaque: true,
                };
                let bvh = cache
                    .ensure_blas(
                        &queue,
                        0xD100 + i as u64,
                        1 + i as u64,
                        &[geom],
                        0xE100 + i as u64,
                        false,
                        false,
                    )
                    .expect("batched BLAS");
                sizes.push(bvh.structure.size());
            }
            assert!(
                cache.has_pending_builds(),
                "8 BLASes must share one pending CB"
            );
            assert!(
                cache.has_pending_as_encoder(),
                "BLAS batch must leave the AS encoder open for TLAS"
            );
            assert!(
                cache.pending_scratch_cursor > 0,
                "per-job scratch cursor must advance past offset 0"
            );
            // TLAS opens a new AS encoder after BLAS (phase split) on the same pending CB.
            let instances: Vec<LiveInstance> = (0..N)
                .map(|i| LiveInstance {
                    blas_va: 0xD100 + i as u64,
                    transform: [
                        [1.0, 0.0, 0.0, i as f32 * 2.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    instance_id: i as u32,
                    mask: 0xFF,
                    contribution: 0,
                    flags: 0,
                })
                .collect();
            let _tlas = cache
                .ensure_tlas(&queue, 0xF100, 1, &instances)
                .expect("batched TLAS");
            assert!(
                cache.has_pending_builds() && cache.has_pending_as_encoder(),
                "TLAS must stay on the same pending CB with an open AS encoder (one commit)"
            );
            cache.flush_pending_builds();
            assert!(!cache.has_pending_builds());
            assert!(!cache.has_pending_as_encoder());
            sizes
        };

        let fence = queue.commandBuffer().expect("fence CB");
        fence.commit();
        fence.waitUntilCompleted();
        assert_eq!(
            fence.status(),
            MTLCommandBufferStatus::Completed,
            "fence CB error: {:?}",
            fence.error()
        );
        assert!(
            sizes.iter().all(|&s| s > 0),
            "all 8 acceleration structures must have non-zero size: {sizes:?}"
        );
    }
}

/// Build the set of BLAS guest VAs protected from eviction: all VAs (and alias roots) referenced
/// by live TLASes plus an optional in-progress `keep_va` (and its alias root).
fn blas_eviction_protected(
    tlas_blas_refs: &HashMap<u64, Vec<u64>>,
    blas_alias: &HashMap<u64, u64>,
    keep_va: Option<u64>,
) -> HashSet<u64> {
    let mut protected = HashSet::default();
    for refs in tlas_blas_refs.values() {
        protected.extend(refs.iter().copied());
    }
    if let Some(va) = keep_va {
        protected.insert(va);
        protected.insert(resolve_blas_alias_root(blas_alias, va));
    }
    protected
}

/// Select the oldest ~6.25% LRU BLAS VAs to evict in one O(N) pass, strictly excluding any VA
/// currently referenced by a live TLAS (`protected`).
fn select_blas_eviction_victims(
    bottom_generation: &HashMap<u64, u64>,
    bottom_lru: &HashMap<u64, u64>,
    protected: &HashSet<u64>,
    live_count: usize,
    cap: usize,
) -> Vec<u64> {
    if live_count < cap {
        return Vec::new();
    }
    let target = cap.saturating_sub((cap / 16).max(64));
    let drop_count = live_count.saturating_sub(target);
    if drop_count == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<(u64, u64)> = bottom_generation
        .keys()
        .copied()
        .filter(|va| !protected.contains(va))
        .map(|va| (bottom_lru.get(&va).copied().unwrap_or(0), va))
        .collect();
    let k = drop_count.min(candidates.len());
    if k == 0 {
        return Vec::new();
    }
    if k < candidates.len() {
        candidates.select_nth_unstable_by_key(k, |&(tick, _)| tick);
    }
    candidates[..k].iter().map(|&(_, va)| va).collect()
}

#[cfg(test)]
mod blas_alias_tests {
    use super::{
        HashMap, HashSet, MAX_LIVE_BLAS_DEFAULT, MAX_LIVE_BLAS_MAX, MAX_LIVE_BLAS_MIN,
        blas_eviction_protected, clear_stale_blas_alias, parse_max_live_blas, record_blas_alias,
        resolve_blas_alias_root, select_blas_eviction_victims,
    };

    #[test]
    fn evict_blas_25k_never_drops_active_tlas_refs_and_bounds_pool() {
        let cap = 16_384usize;
        let mut gens: HashMap<u64, u64> =
            HashMap::with_capacity_and_hasher(cap, Default::default());
        let mut lru: HashMap<u64, u64> =
            HashMap::with_capacity_and_hasher(cap, Default::default());
        // 2,500 active scene BLASes (e.g. shoreline/boat geometry) registered early with low ticks.
        let mut protected: HashSet<u64> =
            HashSet::with_capacity_and_hasher(2_500, Default::default());
        for i in 0..2_500u64 {
            let va = 0x1000_0000 + i * 0x1000;
            gens.insert(va, i + 1);
            lru.insert(va, i + 1);
            protected.insert(va);
        }
        // Stream 26,000 total BLAS registrations past the 16,384 cap.
        for i in 2_500..26_000u64 {
            let va = 0x1000_0000 + i * 0x1000;
            if gens.len() >= cap {
                let victims = select_blas_eviction_victims(&gens, &lru, &protected, gens.len(), cap);
                assert!(!victims.is_empty(), "batch eviction must free headroom at cap");
                for old_va in victims {
                    assert!(
                        !protected.contains(&old_va),
                        "active TLAS BLAS {old_va:#x} must never be evicted"
                    );
                    gens.remove(&old_va);
                    lru.remove(&old_va);
                }
                assert!(gens.len() < cap, "pool must remain bounded below cap");
            }
            gens.insert(va, i + 1);
            lru.insert(va, i + 1);
        }
        for &va in &protected {
            assert!(gens.contains_key(&va), "active TLAS BLAS {va:#x} survived 26k stream");
        }
        assert!(gens.len() <= cap);
    }

    #[test]
    fn max_live_blas_defaults_to_32768_and_clamps_override() {
        assert_eq!(MAX_LIVE_BLAS_DEFAULT, 32768);
        assert_eq!(parse_max_live_blas(None), 32768);
        assert_eq!(parse_max_live_blas(Some("")), 32768);
        assert_eq!(parse_max_live_blas(Some("bad")), 32768);
        assert_eq!(parse_max_live_blas(Some("24576")), 24576);
        assert_eq!(parse_max_live_blas(Some("1")), MAX_LIVE_BLAS_MIN);
        assert_eq!(parse_max_live_blas(Some("999999")), MAX_LIVE_BLAS_MAX);
    }

    #[test]
    fn chained_copy_aliases_resolve_to_root() {
        let mut aliases = HashMap::default();
        const A: u64 = 0xA000;
        const B: u64 = 0xB000;
        const C: u64 = 0xC000;
        // A → B → C (copy/compaction chain): each insert stores dest → root A.
        record_blas_alias(&mut aliases, B, A);
        record_blas_alias(&mut aliases, C, B);
        assert_eq!(aliases.get(&B), Some(&A));
        assert_eq!(aliases.get(&C), Some(&A), "C must point at root A, not intermediate B");
        assert_eq!(resolve_blas_alias_root(&aliases, C), A);
        assert_eq!(resolve_blas_alias_root(&aliases, B), A);
        assert_eq!(resolve_blas_alias_root(&aliases, A), A);
    }

    #[test]
    fn self_alias_is_never_inserted() {
        let mut aliases = HashMap::default();
        const A: u64 = 0xA000;
        record_blas_alias(&mut aliases, A, A);
        assert!(aliases.is_empty());
        // Root already resolves to A: recording dest=A, source=A stays empty.
        record_blas_alias(&mut aliases, 0xB000, A);
        record_blas_alias(&mut aliases, A, 0xB000);
        assert!(!aliases.contains_key(&A), "A → A must not be stored");
        assert_eq!(aliases.get(&0xB000), Some(&A));
    }

    #[test]
    fn fresh_blas_at_alias_clears_stale_without_corrupting_others() {
        let mut aliases = HashMap::default();
        const A: u64 = 0xA000;
        const B: u64 = 0xB000;
        const C: u64 = 0xC000;
        const D: u64 = 0xD000;
        const E: u64 = 0xE000;
        const F: u64 = 0xF000;
        record_blas_alias(&mut aliases, B, A);
        record_blas_alias(&mut aliases, C, B); // collapses to C → A
        record_blas_alias(&mut aliases, D, A); // unrelated alias of A
        record_blas_alias(&mut aliases, E, F); // unrelated chain
        // Pre-collapsed leftover: someone still pointed at intermediate B.
        aliases.insert(0xC100, B);

        clear_stale_blas_alias(&mut aliases, B);
        assert!(!aliases.contains_key(&B), "stale B → A must be cleared");
        assert_eq!(aliases.get(&C), Some(&A));
        assert_eq!(aliases.get(&D), Some(&A));
        assert_eq!(aliases.get(&E), Some(&F));
        assert_eq!(
            aliases.get(&0xC100),
            Some(&A),
            "aliases that pointed at B retarget to prior root A"
        );
        assert_eq!(resolve_blas_alias_root(&aliases, C), A);
    }

    #[test]
    fn root_overwrite_or_eviction_clears_dangling_aliases_to_old_root() {
        let mut aliases = HashMap::default();
        const A: u64 = 0xA000;
        const B: u64 = 0xB000;
        const C: u64 = 0xC000;
        const D: u64 = 0xD000;
        const E: u64 = 0xE000;
        record_blas_alias(&mut aliases, B, A);
        record_blas_alias(&mut aliases, C, B); // collapses to C → A
        record_blas_alias(&mut aliases, D, E); // unrelated chain

        // A is a root (not itself an alias): overwriting or evicting A must drop B → A and C → A
        // so later reuse of address A cannot alias B or C to unrelated geometry.
        clear_stale_blas_alias(&mut aliases, A);
        assert!(!aliases.contains_key(&B), "dangling B → old root A must be cleared");
        assert!(!aliases.contains_key(&C), "dangling C → old root A must be cleared");
        assert_eq!(resolve_blas_alias_root(&aliases, B), B);
        assert_eq!(resolve_blas_alias_root(&aliases, C), C);
        assert_eq!(aliases.get(&D), Some(&E), "unrelated alias chain must stay intact");
    }

    #[test]
    fn eviction_protected_set_keeps_in_progress_blas_and_its_alias_root() {
        const ROOT: u64 = 0x10_0000;
        const ALIAS: u64 = 0x20_0000;
        const FRESH: u64 = 0x30_0000;
        let tlas_refs: HashMap<u64, Vec<u64>> = HashMap::default();
        let mut aliases: HashMap<u64, u64> = HashMap::default();
        record_blas_alias(&mut aliases, ALIAS, ROOT);

        let protected = blas_eviction_protected(&tlas_refs, &aliases, Some(ALIAS));
        assert!(protected.contains(&ALIAS));
        assert!(protected.contains(&ROOT));

        // Even with tick 0 (brand-new entry before touch_blas), a protected fresh VA must never
        // be chosen as an eviction victim when the cache hits cap.
        let cap = 128usize;
        let mut gens: HashMap<u64, u64> = HashMap::default();
        let mut lru: HashMap<u64, u64> = HashMap::default();
        for i in 0..cap as u64 {
            let va = 0x40_0000 + i * 0x1000;
            gens.insert(va, i + 1);
            lru.insert(va, i + 1);
        }
        gens.insert(FRESH, 999);
        // Intentionally omit `FRESH` from `lru` (tick 0).
        let protected_fresh = blas_eviction_protected(&tlas_refs, &aliases, Some(FRESH));
        let victims = select_blas_eviction_victims(&gens, &lru, &protected_fresh, cap, cap);
        assert!(!victims.is_empty());
        assert!(
            !victims.contains(&FRESH),
            "in-progress fresh BLAS must never self-evict on cap crossing"
        );
    }
}

// Sorts before other HW-RT GPU tests so ASYNC_RT OnceLock locks ON for this process.
#[cfg(test)]
mod a_async_rt_queue_overlap {
    use super::*;

    #[test]
    fn async_rt_queue_env_parses_opt_in() {
        // SAFETY: test-only process-global env; latch OnceLocks before any ensure_blas.
        unsafe {
            std::env::set_var("BAREMETAL_ASYNC_RT_QUEUE", "1");
            // a_rt_scratch_per_job also needs this latched ON (runs after this module).
            std::env::set_var("BAREMETAL_METAL_RT_SCRATCH_PER_JOB", "1");
        }
        assert!(
            async_rt_queue_enabled(),
            "BAREMETAL_ASYNC_RT_QUEUE=1 must enable early AS commit"
        );
        assert!(
            rt_scratch_per_job_enabled(),
            "scratch-per-job OnceLock must latch ON for later GPU tests"
        );
    }

    #[test]
    fn immutable_decoded_perform_update_skips_refit_and_keeps_ray_hits() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }

        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx: [u16; 3] = [0, 1, 2];
        let vert_bytes = bytemuck_bytes(&verts);
        let idx_bytes = bytemuck_bytes(&idx);
        let (vbuf, ibuf) = metal
            .bvh_metal
            .borrow_mut()
            .ensure_decoded_upload(&dev, 0xDEC0DE, vert_bytes, Some(idx_bytes))
            .expect("decoded upload");

        let geom = LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTL_FLOAT3,
            index: Some((&*ibuf.as_ref().expect("indices"), 0)),
            index_stride: 2,
            index_count: 3,
            transform: None,
            opaque: true,
        };

        let rid_before = {
            let mut cache = metal.bvh_metal.borrow_mut();
            let bvh = cache
                .ensure_blas(&queue, 0xA100, 7, &[geom], 0x51C, false, true)
                .expect("seed ALLOW_UPDATE BLAS");
            let rid = resource_id_public(bvh.structure.gpuResourceID());
            cache.flush_pending_builds();
            rid
        };

        let (rid_after, skipped, refitted) = {
            let mut cache = metal.bvh_metal.borrow_mut();
            let before_skip = cache.refit_skipped();
            let before_refit = cache.refitted();
            let geom = LiveTriangleGeom {
                vertex: &vbuf,
                vertex_offset: 0,
                vertex_stride: 12,
                vertex_count: 3,
                vertex_format: MTL_FLOAT3,
                index: Some((&*ibuf.as_ref().expect("indices"), 0)),
                index_stride: 2,
                index_count: 3,
                transform: None,
                opaque: true,
            };
            // Same content_hash + geom_sig + immutable decoded verts → skip GPU refit.
            let bvh = cache
                .ensure_blas(&queue, 0xA100, 7, &[geom], 0x51C, true, true)
                .expect("unchanged decoded PERFORM_UPDATE");
            let rid = resource_id_public(bvh.structure.gpuResourceID());
            (
                rid,
                cache.refit_skipped() - before_skip,
                cache.refitted() - before_refit,
            )
        };
        assert_eq!(rid_after, rid_before, "skip must keep the same BLAS resource id");
        assert_eq!(skipped, 1, "unchanged decoded PERFORM_UPDATE must count as refit_skipped");
        assert_eq!(refitted, 0, "must not rotate the refit ring");

        let instances = [LiveInstance {
            blas_va: 0xA100,
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: 42,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
        }];
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            cache
                .ensure_tlas(&queue, 0xA200, 1, &instances)
                .expect("TLAS");
            cache.flush_pending_builds();
        }

        let (bound, children) = {
            let cache = metal.bvh_metal.borrow();
            let key = cache.latest_top.expect("latest");
            let tlas = cache.top.get(&key).expect("tlas");
            (tlas.structure.clone(), tlas.children.clone())
        };
        let shader = NSString::from_str(
            r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void skip_probe(instance_acceleration_structure accel [[buffer(0)]],
                       device uint *out [[buffer(1)]]) {
    ray r;
    r.origin = float3(0.25f, 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[0] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    out[1] = as_type<uint>(hit.distance);
}
"#,
        );
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(&shader, None)
            .unwrap();
        let function = lib
            .newFunctionWithName(&NSString::from_str("skip_probe"))
            .unwrap();
        let pso = metal
            .dev
            .newComputePipelineStateWithFunction_error(&function)
            .unwrap();
        let out = metal
            .dev
            .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cb = queue.commandBuffer().unwrap();
        if let Some((event, value)) = metal.hw_rt_sync_event() {
            if value > 0 {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
            }
        }
        let encoder = cb.computeCommandEncoder().unwrap();
        encoder.setComputePipelineState(&pso);
        // SAFETY: bindings match the kernel.
        unsafe {
            encoder.setAccelerationStructure_atBufferIndex(Some(&bound), 0);
            encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        for child in &children {
            encoder.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
        }
        encoder.useResource_usage(ProtocolObject::from_ref(&*bound), MTLResourceUsage::Read);
        let size = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size, size);
        encoder.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        // SAFETY: GPU finished.
        let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 2) };
        assert_eq!(words[0], 42, "skipped-refit BLAS must still ray-hit");
        assert_eq!(words[1], 1.0f32.to_bits(), "RayT parity");
    }

    #[test]
    fn idle_blas_refit_rings_retire_inactive_slots_while_keeping_active_and_recent_rings() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }

        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx: [u16; 3] = [0, 1, 2];
        // Title-like shared buffers (not `decoded_uploads`) so every `PERFORM_UPDATE` refits into the 4-slot ring.
        let vbuf = upload_bytes(&dev, bytemuck_bytes(&verts)).expect("vbuf");
        let ibuf = upload_bytes(&dev, bytemuck_bytes(&idx)).expect("ibuf");
        let geoms = [LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTL_FLOAT3,
            index: Some((&ibuf, 0)),
            index_stride: 2,
            index_count: 3,
            transform: None,
            opaque: true,
        }];

        const VA_IDLE: u64 = 0xB100;
        const VA_ACTIVE: u64 = 0xB200;
        const VA_ORPHAN: u64 = 0xB300;

        const LAST_STEP: u64 = 1 + TLAS_RING as u64;
        let mut cache = metal.bvh_metal.borrow_mut();
        for va in [VA_IDLE, VA_ACTIVE, VA_ORPHAN] {
            let _ = cache
                .ensure_blas(&queue, va, 1, &geoms, 0x111, false, true)
                .expect("seed ALLOW_UPDATE");
            for step in 2..=LAST_STEP {
                let _ = cache
                    .ensure_blas(&queue, va, step, &geoms, 0x111, true, true)
                    .expect("refit into ring slot");
            }
        }
        cache.flush_pending_builds();
        // Reset test-local tick after flush (immune to global FRAME_EPOCH from prior tests).
        cache.frame_tick = 0;
        for ring in cache.blas_refit_pool.values_mut() {
            ring.last_refit_frame = 0;
        }

        let slot_count = |c: &BvhMetalCache, va: u64| -> usize {
            c.blas_refit_pool
                .get(&va)
                .map_or(0, |r| r.structures.iter().flatten().count())
        };
        assert_eq!(slot_count(&cache, VA_IDLE), TLAS_RING);
        assert_eq!(slot_count(&cache, VA_ACTIVE), TLAS_RING);
        assert_eq!(slot_count(&cache, VA_ORPHAN), TLAS_RING);

        let idle_active_ptr = Retained::as_ptr(
            &cache
                .bottom
                .get(&(VA_IDLE, LAST_STEP))
                .expect("active idle BLAS")
                .structure,
        ) as usize;

        // Simulate an orphaned refit ring whose VA was dropped from `bottom_generation`.
        cache.bottom_generation.remove(&VA_ORPHAN);
        cache.bottom.remove(&(VA_ORPHAN, LAST_STEP));

        // Advance 100 frames (crosses cadence tick 64 where idle age 64 < 120):
        // orphan ring is removed + retired; both live rings stay at TLAS_RING slots.
        let retired_before_orphan = cache.retired_as.len();
        for _ in 0..100 {
            cache.advance_frame();
        }
        assert!(
            !cache.blas_refit_pool.contains_key(&VA_ORPHAN),
            "orphaned refit ring must be removed on trim cadence"
        );
        assert_eq!(
            cache.retired_as.len(),
            retired_before_orphan + TLAS_RING,
            "all orphan ring slots must route through completion-safe retired_as"
        );
        assert_eq!(slot_count(&cache, VA_IDLE), TLAS_RING);
        assert_eq!(slot_count(&cache, VA_ACTIVE), TLAS_RING);

        // Refresh VA_ACTIVE at frame 100 so at tick 128 its idle age is 28 (< 120).
        let _ = cache
            .ensure_blas(&queue, VA_ACTIVE, LAST_STEP + 1, &geoms, 0x111, true, true)
            .expect("refresh active BLAS");
        assert_eq!(
            cache.blas_refit_pool[&VA_ACTIVE].last_refit_frame,
            100
        );

        // Advance 28 frames to tick 128 (2 * REFIT_TRIM_CADENCE):
        // VA_IDLE (idle 128 >= 120) retires its inactive slots via retired_as and keeps its active AS.
        // VA_ACTIVE (idle 28 < 120) keeps all TLAS_RING slots untouched.
        let retired_before_idle = cache.retired_as.len();
        for _ in 0..28 {
            cache.advance_frame();
        }
        assert_eq!(
            cache.retired_as.len(),
            retired_before_idle + (TLAS_RING - 1),
            "idle ring must retire exactly TLAS_RING - 1 inactive historical slots via retired_as"
        );
        assert_eq!(
            slot_count(&cache, VA_IDLE),
            1,
            "idle ring must retain only the 1 active bottom AS slot"
        );
        let kept_ptr = cache.blas_refit_pool[&VA_IDLE]
            .structures
            .iter()
            .flatten()
            .next()
            .map(|s| Retained::as_ptr(s) as usize)
            .expect("kept active slot");
        assert_eq!(
            kept_ptr, idle_active_ptr,
            "kept ring slot must be the exact active bottom AS"
        );
        assert_eq!(
            Retained::as_ptr(&cache.bottom[&(VA_IDLE, LAST_STEP)].structure) as usize,
            idle_active_ptr,
            "active bottom BLAS entry must remain intact"
        );
        assert_eq!(
            slot_count(&cache, VA_ACTIVE),
            TLAS_RING,
            "active ring (<120 frames idle) must keep all TLAS_RING slots untouched"
        );
        cache.flush_pending_builds();
    }

    #[test]
    fn mtl4_async_rt_queue_orders_producer_lazily_and_preserves_unrelated_open_batches() {
        use crate::backend::ComputeBackend as _;
        use crate::mtl4::{FlushReason, flush_mtl4_open_batches_now, flush_reason_count};
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        struct Mtl4Reset;
        impl Drop for Mtl4Reset {
            fn drop(&mut self) {
                crate::mtl4::set_mtl4_batch_for_test(None);
                crate::mtl4::set_mtl4_render_for_test(None);
                crate::mtl4::set_mtl4_for_test(None);
            }
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        crate::mtl4::set_mtl4_for_test(Some(true));
        crate::mtl4::set_mtl4_render_for_test(Some(true));
        crate::mtl4::set_mtl4_batch_for_test(Some(true));
        let _mtl4_reset = Mtl4Reset;
        let _async_reset = AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(
            false,
        )));

        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let metal = metal.with_heap_sets();
        if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }
        if !crate::mtl4::mtl4_enabled() {
            return;
        }

        let q_gfx = metal.create_queue().expect("gfx queue");
        let q_other = metal.create_queue().expect("unrelated queue");
        let Some(_) = q_gfx.5.borrow().as_ref() else {
            return;
        };

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt_gfx = metal.create_texture(&rt_desc).expect("rt_gfx");
        let rt_other = metal.create_texture(&rt_desc).expect("rt_other");

        // GPU-written vertex buffer: CPU zeros `dst_vb`, GPU copies valid triangle from `src_vb`.
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idx: [u16; 3] = [0, 1, 2];
        let (src_vb, src_vb_base) = metal.host_buffer(64).expect("src_vb");
        let (dst_vb, dst_vb_base) = metal.host_buffer(64).expect("dst_vb");
        let (ibuf, ibuf_base) = metal.host_buffer(16).expect("ibuf");
        // SAFETY: freshly allocated shared host buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(bytemuck_bytes(&verts).as_ptr(), src_vb_base, 36);
            std::ptr::write_bytes(dst_vb_base, 0x00, 64);
            std::ptr::copy_nonoverlapping(bytemuck_bytes(&idx).as_ptr(), ibuf_base, 6);
        }

        flush_mtl4_open_batches_now();
        let sig_ev0 = flush_reason_count(FlushReason::SignalEvent);
        let flush_now0 = flush_reason_count(FlushReason::FlushNow);

        // 1. Open an unrelated queue's OpenBatch (must NEVER be flushed by RT builds).
        metal
            .submit_passes(
                &q_other,
                &PassSubmission {
                    waits: &[],
                    passes: &[Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &rt_other,
                            clear: Some([0.1, 0.2, 0.3, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    })],
                    signals: &[],
                },
            )
            .expect("unrelated render submit");
        assert!(q_other.5.borrow().as_ref().expect("mtl4").has_open_batch());

        // 2. Submit graphics work (render + GPU vertex copy simulating skinning) on `q_gfx`.
        metal
            .submit_passes(
                &q_gfx,
                &PassSubmission {
                    waits: &[],
                    passes: &[
                        Pass::Render(RenderPass {
                            color: vec![ColorTarget {
                                texture: &rt_gfx,
                                clear: Some([0.0, 0.0, 0.0, 1.0]),
                            }],
                            depth: None,
                            draws: Vec::new(),
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        }),
                        Pass::Blit(vec![BlitOp::Copy {
                            src: (&src_vb, src_vb_base),
                            dst: (&dst_vb, dst_vb_base),
                            len: 36,
                        }]),
                    ],
                    signals: &[],
                },
            )
            .expect("gfx skinning copy submit");
        assert!(q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch());

        // 3. `hw_rt_order_after_queue(q_gfx)` attaches `pre_build_event` lazily onto `q_gfx`'s
        //    OpenBatch with ZERO immediate SignalEvent flush; repeating with no new submits is a no-op.
        metal
            .hw_rt_order_after_queue(&q_gfx)
            .expect("first hw_rt_order_after_queue");
        let pre_serial_after_first = metal.bvh_metal.borrow().pre_build_serial;
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "hw_rt_order_after_queue must lazily attach onto Metal 4 OpenBatch without splitting CB"
        );
        assert_eq!(
            flush_reason_count(FlushReason::SignalEvent),
            sig_ev0,
            "zero SignalEvent flushes when attaching to Metal 4 OpenBatch"
        );
        metal
            .hw_rt_order_after_queue(&q_gfx)
            .expect("deduped hw_rt_order_after_queue");
        assert_eq!(
            metal.bvh_metal.borrow().pre_build_serial,
            pre_serial_after_first,
            "unchanged queue tip must deduplicate repeated hw_rt_order_after_queue"
        );

        // 4. Encode BLAS + TLAS from the GPU-written `dst_vb`. Under `BAREMETAL_ASYNC_RT_QUEUE=1`,
        //    `hw_rt_flush_async_builds` (once per drain) commits `build_queue`, flushing ONLY
        //    `q_gfx`'s OpenBatch (producer of `pre_build_event`) while keeping `q_other`'s open.
        let geom = LiveTriangleGeom {
            vertex: &dst_vb.buf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTL_FLOAT3,
            index: Some((&ibuf.buf, 0)),
            index_stride: 2,
            index_count: 3,
            transform: None,
            opaque: true,
        };
        metal
            .hw_rt_ensure_blas(0xB1B0, 1, &[geom], 0xB1B1, false, true)
            .expect("ensure_blas from GPU-written vertices");
        let instances = [LiveInstance {
            blas_va: 0xB1B0,
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: 77,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
        }];
        metal
            .hw_rt_ensure_tlas(0xB1B2, 1, &instances)
            .expect("ensure_tlas");
        if async_rt_queue_enabled() {
            assert!(
                metal.bvh_metal.borrow().has_pending_builds(),
                "ASYNC_RT_QUEUE defers AS commit until drain-batch flush"
            );
            metal.hw_rt_flush_async_builds();
        } else {
            metal.bvh_metal.borrow_mut().flush_pending_builds();
        }
        assert!(
            !metal.bvh_metal.borrow().has_pending_builds(),
            "AS CB must be committed once per drain via hw_rt_flush_async_builds"
        );
        assert!(
            !q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "producer queue carrying pre_build_event MUST be flushed before build_queue commit"
        );
        assert!(
            q_other.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "unrelated queue's OpenBatch MUST remain open when build_queue flushes"
        );
        assert_eq!(
            flush_reason_count(FlushReason::FlushNow),
            flush_now0,
            "flush_pending_builds must NEVER call global flush_mtl4_open_batches_now"
        );

        // 5. Verify GPU rayquery waiting on `hw_rt_sync_event()` hits the GPU-written triangle!
        let (event, val) = metal.hw_rt_sync_event().expect("sync event");
        assert!(val > 0);
        let (bound, children, _, _) = metal.hw_rt_tlas_bind().expect("tlas bind");
        let shader = NSString::from_str(
            r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void hit_id(instance_acceleration_structure accel [[buffer(0)]],
                   device uint *out [[buffer(1)]]) {
    ray r;
    r.origin = float3(0.25f, 0.25f, 1.0f);
    r.direction = float3(0.0f, 0.0f, -1.0f);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[0] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
}
"#,
        );
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(&shader, None)
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("hit_id"))
            .expect("hit_id");
        let pso = metal
            .dev
            .newComputePipelineStateWithFunction_error(&f)
            .expect("pso");
        let out = metal
            .dev
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .expect("out");
        let trace_q = metal.dev.newCommandQueue().expect("trace_q");
        let cb = trace_q.commandBuffer().expect("cb");
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), val);
        let enc = cb.computeCommandEncoder().expect("enc");
        enc.setComputePipelineState(&pso);
        // SAFETY: buffer indices match kernel signature.
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&bound), 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        let child_refs: Vec<&ProtocolObject<dyn MTLResource>> = children
            .iter()
            .map(|c| ProtocolObject::from_ref(&**c))
            .collect();
        if !child_refs.is_empty() {
            // SAFETY: every child pointer is valid and retained for the duration of the CB.
            unsafe {
                enc.useResources_count_usage(
                    NonNull::new(child_refs.as_ptr() as *mut _).unwrap(),
                    child_refs.len(),
                    MTLResourceUsage::Read,
                );
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "trace CB failed: {:?}", cb.error());
        // SAFETY: GPU completed; 4-byte shared output buffer is readable.
        let hit_id = unsafe { *out.contents().as_ptr().cast::<u32>() };
        assert_eq!(
            hit_id, 77,
            "RT trace must hit exact GPU-written triangle ordered via pre_build_event -> build_event"
        );
        flush_mtl4_open_batches_now();
    }

    fn bytemuck_bytes<T: Copy>(v: &[T]) -> &[u8] {
        // SAFETY: T is Copy POD used only for test vertex/index uploads.
        unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        }
    }
}

#[cfg(test)]
mod top_refit_and_blas_rebuild_cadence_tests {
    use super::*;

    struct CadenceGuard;
    impl Drop for CadenceGuard {
        fn drop(&mut self) {
            set_tlas_refit_cadence_for_test(None);
            set_blas_rebuild_cadence_for_test(None);
        }
    }

    fn inst(id: u32, blas_va: u64, tx: f32) -> LiveInstance {
        LiveInstance {
            blas_va,
            transform: [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: id,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
        }
    }

    fn trace_single_ray(
        dev: &Device,
        queue: &CommandQueue,
        metal: &crate::metal::Metal,
        tlas: &AccelerationStructure,
        children: &[AccelerationStructure],
        origin: [f32; 3],
    ) -> u32 {
        let shader = NSString::from_str(&format!(
            r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void probe(instance_acceleration_structure accel [[buffer(0)]],
                  device uint *out [[buffer(1)]]) {{
    ray r;
    r.origin = float3({:.4}f, {:.4}f, {:.4}f);
    r.direction = float3(0.0f, 0.0f, -1.0f);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[0] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
}}
"#,
            origin[0], origin[1], origin[2]
        ));
        let lib = dev.newLibraryWithSource_options_error(&shader, None).unwrap();
        let f = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pso = dev.newComputePipelineStateWithFunction_error(&f).unwrap();
        let out = dev
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cb = queue.commandBuffer().unwrap();
        if let Some((ev, val)) = metal.hw_rt_sync_event()
            && val > 0
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), val);
        }
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        // SAFETY: buffer bindings match kernel signature.
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(tlas), 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        for child in children {
            enc.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
        }
        enc.useResource_usage(ProtocolObject::from_ref(&**tlas), MTLResourceUsage::Read);
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        // SAFETY: GPU finished; 4-byte shared buffer readable.
        unsafe { *out.contents().as_ptr().cast::<u32>() }
    }

    #[test]
    fn parse_and_gate_tlas_refit_and_blas_rebuild_cadence_fail_closed() {
        // BAREMETAL_METAL_RT_TOP_REFIT: default 0 (off); N < 2 disables; N >= 2 enables.
        assert_eq!(parse_tlas_refit_cadence(None), 0);
        assert_eq!(parse_tlas_refit_cadence(Some("0")), 0);
        assert_eq!(parse_tlas_refit_cadence(Some("1")), 0);
        assert_eq!(parse_tlas_refit_cadence(Some("bad")), 0);
        assert_eq!(parse_tlas_refit_cadence(Some("2")), 2);
        assert_eq!(parse_tlas_refit_cadence(Some("12")), 12);

        // Flag off -> exact no-op (always false).
        assert!(!should_refit_tlas(0, 0, true, true, true, true));
        assert!(!should_refit_tlas(1, 0, true, true, true, true));
        // N = 4: refit for prev_refit_count = 0, 1, 2; full rebuild on 3 (4th frame).
        assert!(should_refit_tlas(4, 0, true, true, true, true));
        assert!(should_refit_tlas(4, 1, true, true, true, true));
        assert!(should_refit_tlas(4, 2, true, true, true, true));
        assert!(!should_refit_tlas(4, 3, true, true, true, true));
        // Any mismatch fails closed to full build.
        assert!(!should_refit_tlas(12, 0, false, true, true, true));
        assert!(!should_refit_tlas(12, 0, true, false, true, true));
        assert!(!should_refit_tlas(12, 0, true, true, false, true));
        assert!(!should_refit_tlas(12, 0, true, true, true, false));

        // BAREMETAL_METAL_BLAS_REBUILD_CADENCE: default 64, 0 disables.
        assert_eq!(parse_blas_rebuild_cadence(None), 64);
        assert_eq!(parse_blas_rebuild_cadence(Some("0")), 0);
        assert_eq!(parse_blas_rebuild_cadence(Some("bad")), 64);
        assert_eq!(parse_blas_rebuild_cadence(Some("32")), 32);
        assert_eq!(parse_blas_rebuild_cadence(Some("1")), 1);

        assert!(!should_force_blas_rebuild(1000, 0));
        assert!(!should_force_blas_rebuild(0, 64));
        assert!(!should_force_blas_rebuild(62, 64));
        assert!(should_force_blas_rebuild(63, 64));
        assert!(should_force_blas_rebuild(0, 1));
    }

    #[test]
    fn gpu_tlas_refit_cadence_refits_then_rebuilds_and_fails_closed_on_mismatches() {
        let _guard = CadenceGuard;
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }

        let verts_a: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let verts_b: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let vbuf_a = upload(&dev, &verts_a).expect("vbuf_a");
        let vbuf_b = upload(&dev, &verts_b).expect("vbuf_b");
        let vbuf_c = upload(&dev, &verts_a).expect("vbuf_c");
        fn mk_geom(v: &SharedBuffer) -> LiveTriangleGeom<'_> {
            LiveTriangleGeom {
                vertex: v,
                vertex_offset: 0,
                vertex_stride: 12,
                vertex_count: 3,
                vertex_format: MTL_FLOAT3,
                index: None,
                index_stride: 0,
                index_count: 0,
                transform: None,
                opaque: true,
            }
        }

        const BLAS_A: u64 = 0x7100;
        const BLAS_B: u64 = 0x7200;
        const BLAS_C: u64 = 0x7300;
        const TLAS_OFF: u64 = 0x8100;
        const TLAS_ON: u64 = 0x8200;

        {
            let mut cache = metal.bvh_metal.borrow_mut();
            cache
                .ensure_blas(&queue, BLAS_A, 1, &[mk_geom(&vbuf_a)], 0x11, false, true)
                .expect("BLAS_A");
            cache
                .ensure_blas(&queue, BLAS_B, 1, &[mk_geom(&vbuf_b)], 0x22, false, false)
                .expect("BLAS_B");
            cache
                .ensure_blas(&queue, BLAS_C, 1, &[mk_geom(&vbuf_c)], 0x33, false, false)
                .expect("BLAS_C");
            cache.flush_pending_builds();
        }

        // 1. Flag OFF (cadence = 0): exact no-op — every TLAS miss does a full rebuild, 0 refits.
        set_tlas_refit_cadence_for_test(Some(0));
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let r0 = cache.tlas_refitted();
            let b0 = cache.tlas_rebuilt();
            for step in 0..4u64 {
                let instances = [
                    inst(10, BLAS_A, step as f32),
                    inst(20, BLAS_B, 5.0 + step as f32),
                ];
                cache
                    .ensure_tlas(&queue, TLAS_OFF, 100 + step, &instances)
                    .expect("flag-off TLAS");
            }
            cache.flush_pending_builds();
            assert_eq!(cache.tlas_refitted() - r0, 0, "flag-off must perform 0 TLAS refits");
            assert_eq!(cache.tlas_rebuilt() - b0, 4, "flag-off must full-build all 4 misses");
            assert!(
                cache.tlas_pool[&TLAS_OFF].last_refittable.is_none(),
                "flag-off must not track refittable TLAS state"
            );
        }

        // 2. Cadence N = 4: build 1 -> refit 1..3 -> full rebuild on 4th update -> refit on 5th.
        set_tlas_refit_cadence_for_test(Some(4));
        set_blas_rebuild_cadence_for_test(Some(0)); // isolate TLAS test from BLAS periodic rebuild
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let r0 = cache.tlas_refitted();
            let b0 = cache.tlas_rebuilt();

            // Frame 0: initial full build (with Refit usage).
            let f0 = [inst(10, BLAS_A, 0.0), inst(20, BLAS_B, 4.0)];
            cache.ensure_tlas(&queue, TLAS_ON, 1, &f0).expect("f0");
            assert_eq!((cache.tlas_rebuilt() - b0, cache.tlas_refitted() - r0), (1, 0));
            assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, 0);

            // Frames 1..=3: moving transforms, same instance count & child set -> 3 refits!
            for step in 1..=3u64 {
                let tx_a = step as f32 * 0.5;
                let tx_b = 4.0 + step as f32 * 0.5;
                let fi = [inst(10, BLAS_A, tx_a), inst(20, BLAS_B, tx_b)];
                cache.ensure_tlas(&queue, TLAS_ON, 1 + step, &fi).expect("refit");
                assert_eq!(cache.tlas_refitted() - r0, step);
                assert_eq!(cache.tlas_rebuilt() - b0, 1);
                assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, step as u32);
            }
            cache.flush_pending_builds();
        }
        // RayQuery on refitted TLAS after frame 3 (tx_a = 1.5, tx_b = 5.5).
        {
            let (bound, children) = {
                let cache = metal.bvh_metal.borrow();
                let tlas = &cache.top[&(TLAS_ON, 4)];
                (tlas.structure.clone(), tlas.children.clone())
            };
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [1.75, 0.25, 1.0]),
                10,
                "refitted TLAS must hit moved instance 10 at x=1.75"
            );
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [5.75, 0.25, 1.0]),
                20,
                "refitted TLAS must hit moved instance 20 at x=5.75"
            );
        }

        // Frame 4 (4th update -> cadence N=4 triggers full rebuild, resetting refit_count = 0),
        // followed by Frame 5 (refit #1 of next cycle with a dynamic child BLAS refit in parallel),
        // then fail-closed checks on instance count change and child BLAS set swap!
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let r0 = cache.tlas_refitted();
            let b0 = cache.tlas_rebuilt();

            // Frame 4: cadence boundary -> full rebuild.
            let f4 = [inst(10, BLAS_A, 2.0), inst(20, BLAS_B, 6.0)];
            cache.ensure_tlas(&queue, TLAS_ON, 5, &f4).expect("f4 rebuild");
            assert_eq!((cache.tlas_rebuilt() - b0, cache.tlas_refitted() - r0), (1, 0));
            assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, 0);

            // Frame 5: refit dynamic BLAS_A (rotates BLAS ring slot) + move TLAS -> TLAS refits cleanly!
            let moved_a: [[f32; 3]; 3] = [[0.2, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 1.0, 0.0]];
            // SAFETY: shared buffer write before encode.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    moved_a.as_ptr().cast::<u8>(),
                    vbuf_a.contents().as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&moved_a),
                );
            }
            cache
                .ensure_blas(&queue, BLAS_A, 2, &[mk_geom(&vbuf_a)], 0x11, true, true)
                .expect("refit BLAS_A");
            let f5 = [inst(10, BLAS_A, 3.0), inst(20, BLAS_B, 7.0)];
            cache.ensure_tlas(&queue, TLAS_ON, 6, &f5).expect("f5 refit");
            assert_eq!((cache.tlas_rebuilt() - b0, cache.tlas_refitted() - r0), (1, 1));
            assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, 1);

            // Frame 6: instance count change (2 -> 3) -> fails closed to full rebuild!
            let f6 = [
                inst(10, BLAS_A, 3.0),
                inst(20, BLAS_B, 7.0),
                inst(30, BLAS_C, 11.0),
            ];
            cache.ensure_tlas(&queue, TLAS_ON, 7, &f6).expect("f6 count change");
            assert_eq!((cache.tlas_rebuilt() - b0, cache.tlas_refitted() - r0), (2, 1));
            assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, 0);

            // Frame 7: same instance count (3) but child BLAS set swap (BLAS_C -> BLAS_B) -> fails closed!
            let f7 = [
                inst(10, BLAS_A, 3.5),
                inst(20, BLAS_B, 7.5),
                inst(30, BLAS_B, 11.5),
            ];
            cache.ensure_tlas(&queue, TLAS_ON, 8, &f7).expect("f7 child set swap");
            assert_eq!((cache.tlas_rebuilt() - b0, cache.tlas_refitted() - r0), (3, 1));
            assert_eq!(cache.tlas_pool[&TLAS_ON].refit_count, 0);
            cache.flush_pending_builds();
        }
        // Verify Frame 7 RayQuery hits all 3 instances cleanly.
        {
            let (bound, children) = {
                let cache = metal.bvh_metal.borrow();
                let tlas = &cache.top[&(TLAS_ON, 8)];
                (tlas.structure.clone(), tlas.children.clone())
            };
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [3.95, 0.25, 1.0]),
                10
            );
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [7.75, 0.25, 1.0]),
                20
            );
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [11.75, 0.25, 1.0]),
                30
            );
        }
    }

    #[test]
    fn gpu_periodic_dynamic_blas_rebuild_cadence_refreshes_tree_and_resets_counter() {
        let _guard = CadenceGuard;
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }

        let verts0: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let vbuf = upload(&dev, &verts0).expect("vbuf");
        let mk_geom = || LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTL_FLOAT3,
            index: None,
            index_stride: 0,
            index_count: 0,
            transform: None,
            opaque: true,
        };
        let set_verts = |dx: f32| {
            let v: [[f32; 3]; 3] = [[dx, 0.0, 0.0], [dx + 1.0, 0.0, 0.0], [dx, 1.0, 0.0]];
            // SAFETY: shared buffer updated before Metal encode.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    v.as_ptr().cast::<u8>(),
                    vbuf.contents().as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&v),
                );
            }
        };

        const VA_CADENCE: u64 = 0x9100;
        const VA_DISABLED: u64 = 0x9200;
        const TLAS_VA: u64 = 0x9300;

        // 1. Cadence N = 4: updates 1..=3 refit; update 4 forces full PreferFastIntersection|Refit
        //    rebuild & resets refit_count = 0; updates 5..=7 refit; update 8 forces 2nd rebuild.
        set_blas_rebuild_cadence_for_test(Some(4));
        set_tlas_refit_cadence_for_test(Some(0));
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let r0 = cache.blas_refit_ops();
            let p0 = cache.blas_periodic_rebuilt();
            cache
                .ensure_blas(&queue, VA_CADENCE, 1, &[mk_geom()], 0xAA, false, true)
                .expect("seed");
            assert_eq!((cache.blas_refit_ops() - r0, cache.blas_periodic_rebuilt() - p0), (0, 0));

            for step in 1..=8u32 {
                set_verts(step as f32 * 0.25);
                let _ = cache
                    .ensure_blas(
                        &queue,
                        VA_CADENCE,
                        1 + step as u64,
                        &[mk_geom()],
                        0xAA,
                        true,
                        true,
                    )
                    .expect("update");
                if step % 4 == 0 {
                    assert_eq!(
                        cache.blas_refit_pool[&VA_CADENCE].last_usage,
                        Some(
                            MTLAccelerationStructureUsage::Refit
                                | MTLAccelerationStructureUsage::PreferFastIntersection
                        ),
                        "periodic rebuild at step {step} must use Refit | PreferFastIntersection"
                    );
                    assert_eq!(cache.blas_refit_pool[&VA_CADENCE].refit_count, 0);
                } else {
                    assert_eq!(cache.blas_refit_pool[&VA_CADENCE].refit_count, step % 4);
                }
            }
            assert_eq!(cache.blas_refit_ops() - r0, 6, "6 of 8 updates must refit");
            assert_eq!(cache.blas_periodic_rebuilt() - p0, 2, "steps 4 and 8 must force periodic rebuild");

            // Step 9: refit right after the PreferFastIntersection|Refit rebuild + trace RayQuery!
            set_verts(2.5);
            cache
                .ensure_blas(&queue, VA_CADENCE, 10, &[mk_geom()], 0xAA, true, true)
                .expect("post-rebuild refit");
            assert_eq!(cache.blas_refit_ops() - r0, 7);
            assert_eq!(cache.blas_refit_pool[&VA_CADENCE].refit_count, 1);

            cache
                .ensure_tlas(&queue, TLAS_VA, 1, &[inst(55, VA_CADENCE, 0.0)])
                .expect("TLAS for rebuilt BLAS");
            cache.flush_pending_builds();
        }
        {
            let (bound, children) = {
                let cache = metal.bvh_metal.borrow();
                let tlas = &cache.top[&(TLAS_VA, 1)];
                (tlas.structure.clone(), tlas.children.clone())
            };
            assert_eq!(
                trace_single_ray(&dev, &queue, &metal, &bound, &children, [2.75, 0.25, 1.0]),
                55,
                "post-periodic-rebuild refitted BLAS must hit triangle at x=2.75"
            );
        }

        // 2. Disabled (cadence = 0): all 6 updates refit, 0 periodic rebuilds.
        set_blas_rebuild_cadence_for_test(Some(0));
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let r0 = cache.blas_refit_ops();
            let p0 = cache.blas_periodic_rebuilt();
            set_verts(0.0);
            cache
                .ensure_blas(&queue, VA_DISABLED, 1, &[mk_geom()], 0xBB, false, true)
                .expect("seed disabled");
            for step in 1..=6u32 {
                set_verts(step as f32 * 0.1);
                cache
                    .ensure_blas(
                        &queue,
                        VA_DISABLED,
                        1 + step as u64,
                        &[mk_geom()],
                        0xBB,
                        true,
                        true,
                    )
                    .expect("disabled refit");
            }
            cache.flush_pending_builds();
            assert_eq!(cache.blas_refit_ops() - r0, 6);
            assert_eq!(cache.blas_periodic_rebuilt() - p0, 0);
            assert_eq!(cache.blas_refit_pool[&VA_DISABLED].refit_count, 6);
        }
    }
}

#[cfg(test)]
mod unbounded_pool_scope_tests {
    use super::*;

    #[test]
    fn scoped_unbounded_spares_disjoint_buffer_and_poisons_overlap_or_unknown() {
        let mut tracker = GpuBufferWriteTracker::default();
        let e0 = tracker.current_epoch();

        // Writer reach proven inside pool [0x2000, 0x3000): leave [0x1000, 0x1100) alone.
        tracker.record_unbounded_pools(&[(0x2000, 0x3000)], 10);
        let e1 = tracker.current_epoch();
        let disjoint = tracker.query_range(0x1000, 0x1100, e0);
        assert!(
            !disjoint.written_since,
            "buffer outside unbounded writer's pool must not be poisoned"
        );
        assert_eq!(disjoint.latest_serial, 0);

        let overlap = tracker.query_range(0x2800, 0x2900, e0);
        assert!(
            overlap.written_since,
            "buffer overlapping unbounded writer's pool must fail closed"
        );
        assert_eq!(overlap.latest_serial, 10);

        // After acknowledging e1, scoped pool no longer reports written_since.
        let after = tracker.query_range(0x2800, 0x2900, e1);
        assert!(!after.written_since);
        assert_eq!(after.latest_serial, 10);

        // Empty pools = unknown reach → global fail-closed for every buffer.
        tracker.record_unbounded_pools(&[], 20);
        let unknown = tracker.query_range(0x1000, 0x1100, e1);
        assert!(
            unknown.written_since,
            "unresolvable pool must fail closed like record_unbounded"
        );
        assert_eq!(unknown.latest_serial, 20);

        // Invalid-only pools also fail closed.
        let e2 = tracker.current_epoch();
        tracker.record_unbounded_pools(&[(5, 5), (9, 1)], 30);
        let invalid = tracker.query_range(0x9000, 0x9100, e2);
        assert!(
            invalid.written_since,
            "invalid pool list must fail closed"
        );
    }

    #[test]
    fn scoped_unbounded_lets_unchanged_blas_skip_refit() {
        use crate::metal::Metal;
        let Some(metal) = Metal::new().ok() else {
            return;
        };
        let queue = metal.hw_rt_build_queue().expect("build queue");
        let dev = queue.device();
        if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
            return;
        }
        let pool = dev
            .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
            .expect("shared buffer");
        let base = pool.gpuAddress();
        let base_ptr = pool.contents().as_ptr().cast::<u8>();
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let idxs: [u16; 3] = [0, 1, 2];
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), base_ptr, 36);
            std::ptr::copy_nonoverlapping(idxs.as_ptr().cast::<u8>(), base_ptr.add(64), 6);
        }
        let make_geom = || LiveTriangleGeom {
            vertex: pool.as_ref(),
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: 30,
            index: Some((pool.as_ref(), 64)),
            index_stride: 2,
            index_count: 3,
            transform: None,
            opaque: true,
        };
        const VA: u64 = 0xA100_0000;
        const HASH: u64 = 42;
        const SIG: u64 = 7;

        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom()], SIG, false, true)
            .expect("initial dynamic build");

        // Unrelated pool: title geometry must strict_skip (blas_unchanged path).
        let skips_before = cache.refit_skipped();
        let refits_before = cache.refitted();
        cache.record_gpu_write_unbounded_pools(&[(base + 0x800, base + 0xC00)], 1);
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom()], SIG, true, true)
            .expect("perform update after unrelated unbounded");
        assert_eq!(
            cache.refit_skipped(),
            skips_before + 1,
            "BLAS outside unbounded writer's pool must skip refit"
        );
        assert_eq!(cache.refitted(), refits_before);

        // Overlapping pool + completable serial + unchanged bytes: matching digests skip (B).
        let skips_mid = cache.refit_skipped();
        let refits_mid = cache.refitted();
        cache.record_gpu_write_unbounded_pools(&[(base, base + 128)], 1);
        let (gens_after_poison, written) =
            infer_geom_write_gens_with_work_done(&cache, &make_geom(), Some(0), |_| true);
        assert!(
            written,
            "overlapping pool must report written_since for the representative dynamic BLAS"
        );
        assert!(
            matches!(gens_after_poison.vertex, BlasDepWriteGen::Known(_)),
            "quiescent overlapping pool must still yield a Known vertex digest"
        );
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom()], SIG, true, true)
            .expect("perform update after overlapping unbounded, unchanged bytes");
        assert_eq!(
            cache.refit_skipped(),
            skips_mid + 1,
            "unchanged BLAS must skip even when its pool was named by an unbounded writer"
        );
        assert_eq!(cache.refitted(), refits_mid);

        // Overlapping pool + mutated vertex bytes: digest changes → must refit.
        let skips_mut = cache.refit_skipped();
        let refits_mut = cache.refitted();
        unsafe {
            base_ptr.write(0x3F);
        }
        cache.record_gpu_write_unbounded_pools(&[(base, base + 128)], 1);
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom()], SIG, true, true)
            .expect("perform update after overlapping unbounded + edit");
        assert_eq!(
            cache.refitted(),
            refits_mut + 1,
            "touched geometry under overlapping pool must refit"
        );
        assert_eq!(cache.refit_skipped(), skips_mut);

        // Separate buffer (no prior non-zero serial): mark-0 → Unknown → refit.
        let pool0 = dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("mark0 buffer");
        let base0 = pool0.gpuAddress();
        let base0_ptr = pool0.contents().as_ptr().cast::<u8>();
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), base0_ptr, 36);
            std::ptr::copy_nonoverlapping(idxs.as_ptr().cast::<u8>(), base0_ptr.add(64), 6);
        }
        let make_geom0 = || LiveTriangleGeom {
            vertex: pool0.as_ref(),
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: 30,
            index: Some((pool0.as_ref(), 64)),
            index_stride: 2,
            index_count: 3,
            transform: None,
            opaque: true,
        };
        const VA2: u64 = 0xA100_1000;
        let _ = cache
            .ensure_blas(&queue, VA2, HASH, &[make_geom0()], SIG, false, true)
            .expect("seed second dynamic BLAS");
        let skips_end = cache.refit_skipped();
        let refits_end = cache.refitted();
        cache.record_gpu_write_unbounded_pools(&[(base0, base0 + 128)], 0);
        let (mark0_gens, _) =
            infer_geom_write_gens_with_work_done(&cache, &make_geom0(), Some(0), |_| true);
        assert_eq!(
            mark0_gens.vertex,
            BlasDepWriteGen::Unknown,
            "mark-0 overlapping write must keep vertex write-gen Unknown"
        );
        let _ = cache
            .ensure_blas(&queue, VA2, HASH, &[make_geom0()], SIG, true, true)
            .expect("perform update after mark-0 overlapping unbounded");
        assert_eq!(
            cache.refitted(),
            refits_end + 1,
            "mark-0 overlapping pool must fail closed and refit"
        );
        assert_eq!(cache.refit_skipped(), skips_end);
        cache.flush_pending_builds();
    }
}

#[cfg(test)]
#[path = "bvh_metal_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hw_rt_tests.rs"]
mod hw_rt_tests;
