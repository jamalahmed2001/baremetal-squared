use super::*;
use crate::bvh_decode::{self, BOTTOM_LEVEL, Mode, Snapshot, VERSION, decode_bottom};

const INVALID: u32 = u32::MAX;

#[test]
fn geometries_are_immutable_decoded_requires_decoded_uploads() {
    let cache = BvhMetalCache::default();
    assert!(!geometries_are_immutable_decoded(&cache, &[]));
}

#[test]
fn async_rt_queue_enabled_is_bool() {
    // Value depends on process OnceLock (a_async_rt_queue_overlap may latch ON).
    let _ = async_rt_queue_enabled();
}

#[test]
fn blas_write_gens_break_and_revert_force_refit() {
    use BlasDepWriteGen::{Absent, Known, Unknown};

    let stable = [BlasGeomWriteGens {
        vertex: Known(DECODED_IMMUTABLE_WRITE_GEN),
        index: Known(DECODED_IMMUTABLE_WRITE_GEN),
        transform: Absent,
    }];

    // (e) genuinely immutable verts + indices + absent transform → reuse.
    assert!(blas_write_gens_allow_unchanged_reuse(&stable, &stable));

    // (a) changing ONLY vertex write-gen forces refit.
    let mut only_vtx = stable;
    only_vtx[0].vertex = Known(DECODED_IMMUTABLE_WRITE_GEN + 1);
    assert!(!blas_write_gens_allow_unchanged_reuse(&stable, &only_vtx));

    // (b) changing ONLY index write-gen forces refit.
    let mut only_idx = stable;
    only_idx[0].index = Known(DECODED_IMMUTABLE_WRITE_GEN + 1);
    assert!(!blas_write_gens_allow_unchanged_reuse(&stable, &only_idx));

    // (c) changing ONLY transform write-gen forces refit.
    let with_xform = [BlasGeomWriteGens {
        vertex: Known(DECODED_IMMUTABLE_WRITE_GEN),
        index: Known(DECODED_IMMUTABLE_WRITE_GEN),
        transform: Known(7),
    }];
    let xform_bumped = [BlasGeomWriteGens {
        vertex: Known(DECODED_IMMUTABLE_WRITE_GEN),
        index: Known(DECODED_IMMUTABLE_WRITE_GEN),
        transform: Known(8),
    }];
    assert!(blas_write_gens_allow_unchanged_reuse(&with_xform, &with_xform));
    assert!(!blas_write_gens_allow_unchanged_reuse(&with_xform, &xform_bumped));

    // (d) unknown write-gen (GPU-written / aliased) forces refit.
    let unknown_vtx = [BlasGeomWriteGens {
        vertex: Unknown,
        index: Known(DECODED_IMMUTABLE_WRITE_GEN),
        transform: Absent,
    }];
    assert!(!blas_write_gens_allow_unchanged_reuse(&stable, &unknown_vtx));
    assert!(!blas_write_gens_allow_unchanged_reuse(&unknown_vtx, &unknown_vtx));
    let unknown_idx = [BlasGeomWriteGens {
        vertex: Known(DECODED_IMMUTABLE_WRITE_GEN),
        index: Unknown,
        transform: Absent,
    }];
    assert!(!blas_write_gens_allow_unchanged_reuse(&stable, &unknown_idx));
    let unknown_xform = [BlasGeomWriteGens {
        vertex: Known(DECODED_IMMUTABLE_WRITE_GEN),
        index: Known(DECODED_IMMUTABLE_WRITE_GEN),
        transform: Unknown,
    }];
    assert!(!blas_write_gens_allow_unchanged_reuse(&with_xform, &unknown_xform));
}

#[test]
fn retired_as_drain_requires_both_build_event_and_work_done() {
    let mut q: VecDeque<(u64, u64, &str)> = VecDeque::from([
        (5, 10, "a"),
        (6, 12, "b"),
        (7, 15, "c"),
    ]);
    assert!(!retired_as_ready(5, 4, true));
    assert!(!retired_as_ready(5, 5, false));
    assert!(retired_as_ready(5, 5, true));

    // Neither gate alone may drain an entry.
    assert_eq!(drain_retired_queue(&mut q, 6, |m| m <= 9), 0);
    assert_eq!(q.len(), 3);
    assert_eq!(drain_retired_queue(&mut q, 4, |m| m <= 12), 0);
    assert_eq!(q.len(), 3);

    // Entry "a" drains once both build_serial >= 5 and work_mark <= 11.
    assert_eq!(drain_retired_queue(&mut q, 5, |m| m <= 11), 1);
    assert_eq!(q.front().map(|e| e.2), Some("b"));

    // Entry "b" waits until work_mark 12 completes even when build_serial 6 is signaled.
    assert_eq!(drain_retired_queue(&mut q, 6, |m| m <= 11), 0);
    assert_eq!(drain_retired_queue(&mut q, 6, |m| m <= 12), 1);
    assert_eq!(q.front().map(|e| e.2), Some("c"));

    // Entry "c" drains once both reach (7, 15).
    assert_eq!(drain_retired_queue(&mut q, 7, |m| m <= 15), 1);
    assert!(q.is_empty());
}

#[test]
fn rt_residency_needs_commit_skips_unchanged_sorted_set() {
    let committed = [0x100usize, 0x200, 0x300];
    assert!(
        rt_residency_needs_commit(false, &[], &[]),
        "must commit initial set when no slot exists yet"
    );
    assert!(
        rt_residency_needs_commit(false, &committed, &committed),
        "must commit when current slot is missing"
    );
    assert!(
        !rt_residency_needs_commit(true, &committed, &[0x100, 0x200, 0x300]),
        "identical sorted allocation pointers must skip rebuild and commit"
    );
    assert!(
        rt_residency_needs_commit(true, &committed, &[0x100, 0x200, 0x300, 0x400]),
        "added allocation must trigger commit"
    );
    assert!(
        rt_residency_needs_commit(true, &committed, &[0x100, 0x200]),
        "removed allocation must trigger commit"
    );
    assert!(
        rt_residency_needs_commit(true, &committed, &[0x100, 0x250, 0x300]),
        "replaced allocation must trigger commit"
    );
}

#[test]
fn invalidate_guest_as_increments_fail_closed_error_counter() {
    let mut cache = BvhMetalCache::default();
    let before = cache.order_errors();
    cache.invalidate_guest_as(0xDEAD_BEEF);
    assert_eq!(cache.order_errors(), before + 1);
    cache.invalidate_guest_as(0xDEAD_BEEF);
    assert_eq!(cache.order_errors(), before + 2);
    assert!(hw_rt_order_error_count() >= before + 2);
}

#[test]
fn hw_rt_invalidate_guest_as_in_ranges_skips_tlas_protected_blas() {
    let mut cache = BvhMetalCache::default();
    cache.bottom_generation.insert(0xA000, 1);
    cache.bottom_generation.insert(0xB000, 2);
    cache.tlas_blas_refs.insert(0xC000, vec![0xB000]);
    cache.invalidate_guest_as_in_ranges(&[(0xA000, 0xC000)]);
    assert!(!cache.has_blas(0xA000));
    assert!(cache.has_blas(0xB000));
}

#[test]
fn publish_fresh_blas_at_cap_never_self_evicts_or_orphans_bottom_entry() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    if !metal.dev.supportsRaytracing() {
        return;
    }
    let Some(structure) = metal.dev.newAccelerationStructureWithSize(256) else {
        return;
    };
    let make_bvh = || {
        Rc::new(MetalBvh {
            structure: structure.clone(),
            primitive_nodes: Vec::new(),
            bounds: ([0.0; 3], [0.0; 3]),
            root: 0,
            refittable: false,
        })
    };
    const CAP: usize = 64;
    let mut cache = BvhMetalCache::default();
    for i in 0..CAP as u64 {
        let va = 0x1000_0000 + i * 0x1000;
        cache.publish_fresh_blas_with_cap(va, i + 1, i + 1, Vec::new(), make_bvh(), CAP);
    }
    assert_eq!(cache.bottom.len(), CAP);
    assert_eq!(cache.bottom_generation.len(), CAP);

    // Crossing `CAP` triggers batch eviction: the brand-new static BLAS must remain resolvable
    // (`has_blas == true`) with zero orphaned entries in `bottom`.
    const FRESH_VA: u64 = 0x2000_0000;
    const FRESH_HASH: u64 = 0xCAFE_BABE;
    cache.publish_fresh_blas_with_cap(FRESH_VA, FRESH_HASH, 42, Vec::new(), make_bvh(), CAP);
    assert!(
        cache.has_blas(FRESH_VA),
        "newly built static BLAS at cap must not self-evict from bottom_generation"
    );
    assert_eq!(cache.blas_hash(FRESH_VA), Some(FRESH_HASH));
    assert_eq!(
        cache.bottom.len(),
        cache.bottom_generation.len(),
        "bottom and bottom_generation must remain 1:1 with no orphaned MetalBvh"
    );
    assert!(cache.bottom.len() <= CAP);
}

fn tree() -> [u8; 256] {
    let mut bytes = [0u8; 256];
    for (offset, value) in [(0, BOTTOM_LEVEL | VERSION), (4, 3), (48, 13)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (i, word) in [24, INVALID, INVALID, INVALID].into_iter().enumerate() {
        bytes[64 + i * 4..68 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    for (i, value) in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .enumerate()
    {
        bytes[192 + i * 4..196 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// A second BLAS: same triangle translated by (+3, 0, 0).
fn tree_shifted() -> [u8; 256] {
    let mut bytes = tree();
    for (i, value) in [3.0f32, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 1.0, 0.0]
        .into_iter()
        .enumerate()
    {
        bytes[192 + i * 4..196 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn scene_one_instance(blas_root: u32, blas_va_words: u32, user_id: u32, tx: f32) -> [u8; 192] {
    let mut scene = [0u8; 192];
    for (offset, value) in [
        (0, VERSION),
        (4, 2),
        (48, 14),
        (64, 1.0f32.to_bits()),
        (84, 1.0f32.to_bits()),
        (104, 1.0f32.to_bits()),
        (76, tx.to_bits()),
        (112, 0xff00_0000 | user_id),
        (120, blas_root),
        (124, blas_va_words),
    ] {
        scene[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    scene
}

/// Two instance leaves under one 32-bit box root (kind 5 at pointer 13).
fn scene_two_instances(
    a: (u32, u32, u32, f32),
    b: (u32, u32, u32, f32),
) -> Vec<u8> {
    // Header (64) + box kind5 (128) + instance A (128) + instance B (128) = 448
    let mut bytes = vec![0u8; 448];
    for (offset, value) in [(0, VERSION), (4, 6), (48, 13u32)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    // Box node at offset 64, pointer 13 = (64/8)|5 = 13. Children: instance A at 30, B at 46.
    let box_off = 64;
    for (i, child) in [30u32, 46, INVALID, INVALID].into_iter().enumerate() {
        bytes[box_off + i * 4..box_off + i * 4 + 4].copy_from_slice(&child.to_le_bytes());
    }
    // Loosen AABB checks: child 0 and 1 cover a wide range.
    for child in 0..2 {
        for axis in 0..3 {
            let lo = box_off + 16 + child * 24 + axis * 4;
            let hi = lo + 12;
            bytes[lo..lo + 4].copy_from_slice(&(-10.0f32).to_le_bytes());
            bytes[hi..hi + 4].copy_from_slice(&10.0f32.to_le_bytes());
        }
    }
    write_instance(&mut bytes, 192, a.0, a.1, a.2, a.3);
    write_instance(&mut bytes, 320, b.0, b.1, b.2, b.3);
    bytes
}

fn write_instance(bytes: &mut [u8], off: usize, root: u32, va_words: u32, user_id: u32, tx: f32) {
    for (i, value) in [1.0f32, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .enumerate()
    {
        bytes[off + i * 4..off + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[off + 48..off + 52].copy_from_slice(&(0xff00_0000 | user_id).to_le_bytes());
    bytes[off + 52..off + 56].copy_from_slice(&0u32.to_le_bytes());
    bytes[off + 56..off + 60].copy_from_slice(&root.to_le_bytes());
    bytes[off + 60..off + 64].copy_from_slice(&va_words.to_le_bytes());
    bytes[off + 112..off + 116].copy_from_slice(&user_id.to_le_bytes());
}

#[test]
fn maps_triangle_and_rejects_unsound_snapshots() {
    assert!(mode(None).is_none());
    assert!(mode(Some("0")).is_none());
    assert!(mode(Some("1")) == Some(Mode::Build));
    assert!(mode(Some("check")) == Some(Mode::Check));
    let mut bytes = tree();
    let shape = decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Check).unwrap();
    assert_eq!(shape.nodes, [24]);
    assert_eq!(
        shape.triangles,
        [[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
    );
    assert_eq!(
        Snapshot::read(&bytes[..240], true).err(),
        Some(Fallback::OutOfBounds)
    );
    bytes[48] = 14;
    assert_eq!(
        decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
        Some(Fallback::UnsupportedNode),
    );
    bytes[48] = 13;
    bytes[80..84].copy_from_slice(&1.0f32.to_le_bytes());
    assert_eq!(
        decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Check).err(),
        Some(Fallback::InvalidGeometry),
    );
    bytes[64..68].copy_from_slice(&13u32.to_le_bytes());
    assert_eq!(
        decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
        Some(Fallback::VisitedNode),
    );
}

#[test]
fn cache_hits_and_invalidates_on_content_hash() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let mut cache = BvhMetalCache::default();
    let result = cache.rebuild_bottom_with_mode(&queue, 0x1000, 1, &tree(), Mode::Check);
    if matches!(result, Err(Fallback::UnsupportedDevice)) {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let first = result.unwrap().structure.size();
    assert_eq!(cache.built(), 1);
    assert_eq!(cache.cached(), 0);
    assert_eq!(
        cache
            .rebuild_bottom_with_mode(&queue, 0x1000, 1, &tree(), Mode::Check)
            .unwrap()
            .structure
            .size(),
        first
    );
    assert_eq!(cache.built(), 1);
    assert_eq!(cache.cached(), 1);
    cache
        .rebuild_bottom_with_mode(&queue, 0x1000, 2, &tree(), Mode::Check)
        .unwrap();
    assert_eq!(cache.built(), 2);
    assert_eq!(cache.bottom.len(), 1);
    cache.log_summary(true);
    assert_eq!(cache.fallback_reason(), None);
}

#[test]
fn check_mode_diagnostics_on_synthetic_snapshot() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let mut cache = BvhMetalCache::default();
    let mut bad = tree();
    bad[80..84].copy_from_slice(&1.0f32.to_le_bytes());
    let err = cache
        .rebuild_bottom_with_mode(&queue, 0x2000, 1, &bad, Mode::Check)
        .err();
    if err == Some(Fallback::UnsupportedDevice) {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    assert_eq!(err, Some(Fallback::InvalidGeometry));
    assert_eq!(cache.fallback_reason(), Some(Fallback::InvalidGeometry));
    cache.log_summary(true);
}

#[test]
fn live_hook_disabled_by_default() {
    use crate::backend::ComputeBackend;
    assert!(!live_enabled());
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.create_queue().unwrap();
    assert_eq!(
        metal.rebuild_bvh_snapshot(&queue, 0, 0, &tree()),
        Err(Fallback::Disabled)
    );
}

#[test]
fn builds_metal_structure_from_synthetic_bvh() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let result = BvhBuilder::with_mode(&queue, Mode::Check);
    if matches!(result, Err(Fallback::UnsupportedDevice)) {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let builder = result.unwrap();
    let bvh = builder.build_bottom(&tree()).unwrap();
    assert_eq!(bvh.primitive_nodes, [24]);
    assert!(bvh.structure.size() > 0);
    assert_ne!(resource_id(bvh.structure.gpuResourceID()), 0);
    assert_eq!(bvh.bounds, ([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]));
    check_intersections(&queue, &bvh.structure, None, 0);
    let scene = scene_one_instance(bvh.root, 1, 7, 2.0);
    assert_eq!(
        builder.build_top(&scene, |_| None).err(),
        Some(Fallback::MissingBottomLevel),
    );
    let tlas = builder
        .build_top(&scene, |address| (address == 256).then_some(&bvh))
        .unwrap();
    assert_eq!(tlas.instance_nodes, [14]);
    assert_eq!(tlas.children.len(), 1);
    assert!(tlas.structure.size() > 0);
    assert_ne!(resource_id(tlas.structure.gpuResourceID()), 0);
    check_intersections(&queue, &tlas.structure, Some(&bvh.structure), 7);
    let inst = bvh_decode::decode_instance(14, &scene[64..]).unwrap();
    let descriptor = instance_record(&inst, 0).unwrap();
    assert_eq!(descriptor.userID, 7);
    assert_eq!(descriptor.transformationMatrix.columns[3].x, 2.0);
}

#[test]
fn builds_blas_and_two_instance_tlas_on_gpu() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let result = BvhBuilder::with_mode(&queue, Mode::Check);
    if matches!(result, Err(Fallback::UnsupportedDevice)) {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let builder = result.unwrap();
    let blas_a = builder.build_bottom(&tree()).unwrap();
    let blas_b = builder.build_bottom(&tree_shifted()).unwrap();
    assert_ne!(resource_id(blas_a.structure.gpuResourceID()), 0);
    assert_ne!(resource_id(blas_b.structure.gpuResourceID()), 0);
    assert!(blas_a.structure.size() > 0 && blas_b.structure.size() > 0);
    assert_eq!(blas_a.bounds.0, [0.0, 0.0, 0.0]);
    assert_eq!(blas_a.bounds.1, [1.0, 1.0, 0.0]);
    assert_eq!(blas_b.bounds.0, [3.0, 0.0, 0.0]);
    assert_eq!(blas_b.bounds.1, [4.0, 1.0, 0.0]);

    // Instance A → BLAS at VA 0x100 (words=1), user 7, identity+tx0
    // Instance B → BLAS at VA 0x200 (words=2), user 9, identity+tx0 (geometry already shifted)
    let scene = scene_two_instances(
        (blas_a.root, 1, 7, 0.0),
        (blas_b.root, 2, 9, 0.0),
    );
    let tlas = builder
        .build_top(&scene, |address| match address {
            0x100 => Some(&blas_a),
            0x200 => Some(&blas_b),
            _ => None,
        })
        .unwrap();
    assert_eq!(tlas.instance_nodes.len(), 2);
    assert_eq!(tlas.children.len(), 2);
    assert!(tlas.structure.size() > 0);
    let tlas_id = resource_id(tlas.structure.gpuResourceID());
    assert_ne!(tlas_id, 0);
    assert_ne!(tlas_id, resource_id(blas_a.structure.gpuResourceID()));
    assert_ne!(tlas_id, resource_id(blas_b.structure.gpuResourceID()));

    // Hit instance 7 at (0.25,0.25), instance 9 at (3.25,0.25); miss at (10,0.25).
    check_two_instance_hits(
        &queue,
        &tlas.structure,
        &[&blas_a.structure, &blas_b.structure],
    );
}

fn check_intersections(
    queue: &CommandQueue,
    acceleration: &AccelerationStructure,
    instance_child: Option<&AccelerationStructure>,
    expected_id: u32,
) {
    use objc2_foundation::NSString;

    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void probe(primitive_acceleration_structure accel [[buffer(0)]],
                  device uint *out [[buffer(1)]],
                  uint id [[thread_position_in_grid]]) {
    ray r;
    r.origin = float3(id == 0 ? 0.25f : 2.0f, 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data> tester;
    auto hit = tester.intersect(r, accel);
    out[id] = hit.type == intersection_type::triangle ? hit.primitive_id : 0xffffffffu;
    if (id == 0) out[2] = as_type<uint>(hit.distance);
}
kernel void probe_scene(instance_acceleration_structure accel [[buffer(0)]],
                        device uint *out [[buffer(1)]],
                        uint id [[thread_position_in_grid]]) {
    ray r;
    r.origin = float3(id == 0 ? 2.25f : 0.25f, 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[id] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    if (id == 0) out[2] = as_type<uint>(hit.distance);
}
"#,
    );
    let device = queue.device();
    let lib = device
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let entry = if instance_child.is_some() {
        "probe_scene"
    } else {
        "probe"
    };
    let function = lib.newFunctionWithName(&NSString::from_str(entry)).unwrap();
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = device
        .newBufferWithLength_options(12, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = queue.commandBuffer().unwrap();
    let encoder = cb.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pipeline);
    // SAFETY: These are the two bindings declared by the shader. The buffer holds three words.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(acceleration), 0);
        encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
    }
    if let Some(blas) = instance_child {
        encoder.useResource_usage(ProtocolObject::from_ref(&**blas), MTLResourceUsage::Read);
    }
    let size = MTLSize {
        width: 2,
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
    // SAFETY: The buffer holds three aligned u32s and GPU writes completed.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 3) };
    let hit_id = if instance_child.is_some() {
        expected_id
    } else {
        0
    };
    assert_eq!(words, [hit_id, INVALID, 1.0f32.to_bits()]);
}

fn check_two_instance_hits(
    queue: &CommandQueue,
    tlas: &AccelerationStructure,
    children: &[&AccelerationStructure],
) {
    use objc2_foundation::NSString;

    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void probe2(instance_acceleration_structure accel [[buffer(0)]],
                   device uint *out [[buffer(1)]],
                   uint id [[thread_position_in_grid]]) {
    float xs[3] = {0.25f, 3.25f, 10.0f};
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
    let device = queue.device();
    let lib = device
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("probe2"))
        .unwrap();
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = device
        .newBufferWithLength_options(12, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = queue.commandBuffer().unwrap();
    let encoder = cb.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pipeline);
    // SAFETY: Bindings match the kernel; out holds three words.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(tlas), 0);
        encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
    }
    for child in children {
        encoder.useResource_usage(ProtocolObject::from_ref(&***child), MTLResourceUsage::Read);
    }
    let size = MTLSize {
        width: 3,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreads_threadsPerThreadgroup(size, MTLSize {
        width: 3,
        height: 1,
        depth: 1,
    });
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
    // SAFETY: Three u32 results after GPU completion.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 3) };
    assert_eq!(words, [7, 9, INVALID]);
}

#[test]
fn gpu_buffer_write_tracker_distinguishes_overlapping_vs_disjoint_and_unbounded() {
    let mut tracker = GpuBufferWriteTracker::default();
    let e0 = tracker.current_epoch();
    assert_eq!(e0, 0);

    // Unrelated write elsewhere in the same backing buffer: [0x2000, 0x2400).
    tracker.record_span(0x2000, 0x2400, 10);
    let e1 = tracker.current_epoch();
    assert!(e1 > e0);
    let disjoint = tracker.query_range(0x1000, 0x1100, e0);
    assert!(!disjoint.written_since, "disjoint write in same buffer must not trigger");
    assert_eq!(disjoint.latest_serial, 0);

    // Overlapping write touching [0x1080, 0x1200) hits [0x1000, 0x1100).
    tracker.record_span(0x1080, 0x1200, 15);
    let e2 = tracker.current_epoch();
    let overlap = tracker.query_range(0x1000, 0x1100, e1);
    assert!(overlap.written_since, "overlapping write must force refit");
    assert_eq!(overlap.latest_serial, 15);
    // Querying after e2 sees no new writes, while still reporting latest_serial=15 for quiescence.
    let after = tracker.query_range(0x1000, 0x1100, e2);
    assert!(!after.written_since);
    assert_eq!(after.latest_serial, 15);

    // Unbounded write fails closed for every prior epoch.
    tracker.record_unbounded(20);
    let e3 = tracker.current_epoch();
    let ub = tracker.query_range(0x1000, 0x1100, e2);
    assert!(ub.written_since, "unbounded write must fail closed");
    assert_eq!(ub.latest_serial, 20);
    let after_ub = tracker.query_range(0x1000, 0x1100, e3);
    assert!(!after_ub.written_since);
    assert_eq!(after_ub.latest_serial, 20);

    // Ring eviction fails closed for epochs older than the evicted tail.
    for i in 0..=MAX_TRACKED_WRITE_SPANS as u64 {
        tracker.record_span(0x8000_0000 + i * 16, 0x8000_0000 + i * 16 + 8, 100 + i);
    }
    let evicted = tracker.query_range(0x1000, 0x1100, e3);
    assert!(evicted.written_since, "evicted span history must fail closed");
}

#[test]
fn title_buffer_perform_update_skips_unchanged_and_forces_refit_on_overlap_or_edit() {
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::{BlitOp, GraphicsBackend, Pass, PassSubmission};

    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.hw_rt_build_queue().expect("build queue");
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return;
    }

    // One large shared backing buffer (simulating a title pool) holding:
    // - vertices at [0..36)
    // - indices at [64..70)
    // - transform3x4 at [128..176)
    // - unrelated scratch at [512..1024)
    let page = crate::mem::page_size();
    let region = crate::mem::Region::new(page, None).expect("region");
    let pool = metal.wrap_title_memory(region.ptr, region.len).expect("wrap");
    let base_ptr = region.ptr;

    let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let idx: [u16; 3] = [0, 1, 2];
    let xform: [f32; 12] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    // SAFETY: offsets fit inside one page of writable title memory.
    unsafe {
        std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), base_ptr.add(0), 36);
        std::ptr::copy_nonoverlapping(idx.as_ptr().cast::<u8>(), base_ptr.add(64), 6);
        std::ptr::copy_nonoverlapping(xform.as_ptr().cast::<u8>(), base_ptr.add(128), 48);
    }

    let make_geom = |voff: usize, opaque: bool| LiveTriangleGeom {
        vertex: pool.metal_buffer(),
        vertex_offset: voff,
        vertex_stride: 12,
        vertex_count: 3,
        vertex_format: 30, // Float3
        index: Some((pool.metal_buffer(), 64)),
        index_stride: 2,
        index_count: 3,
        transform: Some((pool.metal_buffer(), 128)),
        opaque,
    };

    const VA: u64 = 0x5555_1000;
    const HASH: u64 = 0xCAFE_BABE;
    const SIG: u64 = 0x1234_5678;

    // 1. Initial ALLOW_UPDATE build.
    let rid0 = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let bvh = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, false, true)
            .expect("initial build");
        resource_id_public(bvh.structure.gpuResourceID())
    };

    // 2. Immediate PERFORM_UPDATE with identical data must skip refit and keep RID.
    let (rid1, skips1, refits1) = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let bvh = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("unchanged update 1");
        (
            resource_id_public(bvh.structure.gpuResourceID()),
            cache.refit_skipped(),
            cache.refitted(),
        )
    };
    assert_eq!(rid1, rid0);
    assert_eq!(skips1, 1, "unchanged title-buffer PERFORM_UPDATE must skip");
    assert_eq!(refits1, 0);

    // 3. Unrelated GPU Blit::Fill elsewhere in the SAME backing buffer ([512..1024)) must STILL skip.
    let gfx_q = metal.create_queue().expect("gfx queue");
    let fence = metal.create_fence(0).expect("fence");
    let fill_other = Pass::Blit(vec![BlitOp::Fill {
        dst: (&pool, unsafe { base_ptr.add(512) }),
        len: 512,
        value: 0xAA,
    }]);
    metal
        .submit_passes(
            &gfx_q,
            &PassSubmission {
                waits: &[],
                passes: &[fill_other],
                signals: &[(&fence, 1)],
            },
        )
        .expect("unrelated blit");
    assert!(metal.wait(&fence, 1, 5_000));
    let (rid2, skips2, refits2) = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let bvh = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("unchanged after unrelated blit");
        (
            resource_id_public(bvh.structure.gpuResourceID()),
            cache.refit_skipped(),
            cache.refitted(),
        )
    };
    assert_eq!(rid2, rid0, "unrelated write in same buffer must keep same RID");
    assert_eq!(skips2, 2, "unrelated write in same buffer must skip refit");
    assert_eq!(refits2, 0);

    // 4. Overlapping GPU Blit::Fill that actually changes vertex bytes MUST force refit.
    let fill_vtx = Pass::Blit(vec![BlitOp::Fill {
        dst: (&pool, base_ptr),
        len: 12,
        value: 0xAA, // not 0x00: first float was already 0.0, so zeros would not change the digest
    }]);
    metal
        .submit_passes(
            &gfx_q,
            &PassSubmission {
                waits: &[],
                passes: &[fill_vtx],
                signals: &[(&fence, 2)],
            },
        )
        .expect("overlapping vertex blit");
    assert!(metal.wait(&fence, 2, 5_000));
    // Wait for Metal's completion handler to retire the flight so `work_done` sees quiescence.
    let mark = crate::gfx::work_mark();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !crate::gfx::work_done(mark) {
        assert!(std::time::Instant::now() < deadline, "completion handler timed out");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // Verify fail-closed quiescence: if `work_done` reports false while a GPU write is in flight,
    // vertex write-gen MUST stay `Unknown` (never snapshotting potentially stale pre-GPU CPU RAM).
    {
        let cache = metal.bvh_metal.borrow();
        let (in_flight_gens, _) = infer_geom_write_gens_with_work_done(
            &cache,
            &make_geom(0, true),
            Some(0),
            |_| false,
        );
        assert_eq!(
            in_flight_gens.vertex,
            BlasDepWriteGen::Unknown,
            "in-flight GPU write must fail closed to Unknown"
        );
    }
    let (skips3, refits3) = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("refit after vertex GPU write");
        (cache.refit_skipped(), cache.refitted())
    };
    assert_eq!(skips3, 2);
    assert_eq!(refits3, 1, "overlapping vertex GPU write must force refit");

    // 5. Overlapping GPU write to index span [64..70) MUST force refit.
    let base_gpu = pool.metal_buffer().gpuAddress();
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        cache.record_gpu_write_span(base_gpu + 66, base_gpu + 68, 0);
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("refit after index GPU write");
        assert_eq!(cache.refitted(), 2, "overlapping index GPU write must force refit");
    }

    // 6. Overlapping GPU write to transform span [128..176) MUST force refit.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        cache.record_gpu_write_span(base_gpu + 140, base_gpu + 144, 0);
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("refit after transform GPU write");
        assert_eq!(cache.refitted(), 3, "overlapping transform GPU write must force refit");
    }

    // 7. CPU edit to 1 float of transform (no GPU write) MUST force refit.
    let mut xform_moved = xform;
    xform_moved[3] = 2.5;
    unsafe {
        std::ptr::copy_nonoverlapping(xform_moved.as_ptr().cast::<u8>(), base_ptr.add(128), 48);
    }
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("refit after CPU transform edit");
        assert_eq!(cache.refitted(), 4, "CPU transform edit must force refit");
    }

    // 8. Unchanged again -> skips.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, true)], SIG, true, true)
            .expect("skip after quiescence");
        assert_eq!(cache.refit_skipped(), 3);
        assert_eq!(cache.refitted(), 4);
    }

    // 9. Changed flags (`opaque = false`) even with same geom_sig/hash MUST force refit.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, VA, HASH, &[make_geom(0, false)], SIG, true, true)
            .expect("refit after opaque flag change");
        assert_eq!(cache.refitted(), 5, "changed opaque flag must force refit");
    }

    // 10. Changed geometry count even with same geom_sig/hash MUST force refit.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(
                &queue,
                VA,
                HASH,
                &[make_geom(0, false), make_geom(0, false)],
                SIG,
                true,
                true,
            )
            .expect("refit after geom count change");
        assert_eq!(cache.refitted(), 6, "changed geometry count must force refit");
    }

    // 11. Completable unbounded + unchanged bytes: matching Known digests skip. Mark-0 unbounded
    //     (no completable serial) stays Unknown and must refit.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let skips_before = cache.refit_skipped();
        let refits_before = cache.refitted();
        cache.record_gpu_write_unbounded(1);
        let (gens, written) = infer_geom_write_gens_with_work_done(
            &cache,
            &make_geom(0, false),
            Some(0),
            |_| true,
        );
        assert!(written, "unbounded watermark must report written_since");
        assert!(
            matches!(gens.vertex, BlasDepWriteGen::Known(_)),
            "quiescent unbounded must still hash to Known"
        );
        let _ = cache
            .ensure_blas(
                &queue,
                VA,
                HASH,
                &[make_geom(0, false), make_geom(0, false)],
                SIG,
                true,
                true,
            )
            .expect("skip after quiescent unbounded, unchanged bytes");
        assert_eq!(
            cache.refit_skipped(),
            skips_before + 1,
            "unchanged title BLAS must skip after quiescent unbounded poison"
        );
        assert_eq!(cache.refitted(), refits_before);

        // Global mark-0 unbounded: after a prior non-zero serial on this pool, latest_serial stays
        // non-zero so hashing can still run — mutate a float so the digest changes and forces refit.
        for step in 0..3u64 {
            let mut xform_bump = xform;
            xform_bump[3] = 3.0 + step as f32;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    xform_bump.as_ptr().cast::<u8>(),
                    base_ptr.add(128),
                    48,
                );
            }
            cache.record_gpu_write_unbounded(0);
            let refits_before_m0 = cache.refitted();
            let skips_m0 = cache.refit_skipped();
            let _ = cache
                .ensure_blas(
                    &queue,
                    VA,
                    HASH,
                    &[make_geom(0, false), make_geom(0, false)],
                    SIG,
                    true,
                    true,
                )
                .expect("refit after content change under unbounded write");
            assert_eq!(
                cache.refitted(),
                refits_before_m0 + 1,
                "changed geometry must refit under unbounded write ({step})"
            );
            assert_eq!(cache.refit_skipped(), skips_m0);
        }
        cache.flush_pending_builds();
    }
}

#[test]
fn gpu_buffer_write_tracker_deduplicates_repeated_spans_without_false_eviction() {
    let mut tracker = GpuBufferWriteTracker::default();
    let e0 = tracker.current_epoch();
    // Repeatedly writing the same 16 hot buffer ranges across 10,000 submits must not trigger eviction.
    for round in 0..10_000u64 {
        let base = 0x5000_0000 + (round % 16) * 0x1000;
        tracker.record_span(base, base + 0x100, round);
    }
    let unrelated = tracker.query_range(0x1000, 0x1100, e0);
    assert!(
        !unrelated.explicit_written_since && !unrelated.written_since,
        "repeated writes to identical spans must deduplicate and never poison unrelated ranges via eviction"
    );
    assert_eq!(unrelated.explicit_latest_serial, 0);
}

#[test]
fn inflight_unbounded_write_skips_cpu_blake3_hash_and_still_forces_refit() {
    use crate::metal::Metal;
    let Some(metal) = Metal::new().ok() else { return };
    let queue = metal.hw_rt_build_queue().expect("build queue");
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return;
    }
    let pool = dev
        .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
        .expect("shared buffer");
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

    // 1. Static build (!is_update && !allow_update) must not waste CPU blake3 hashing.
    let hashes_before_static = test_cpu_hash_calls();
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, 0x6000_0000, 1, &[make_geom()], 1, false, false)
            .expect("static build");
    }
    assert_eq!(
        test_cpu_hash_calls(),
        hashes_before_static,
        "static BLAS build must not run CPU blake3 hashing"
    );

    // 2. Dynamic ALLOW_UPDATE build + in-flight unbounded write: must skip CPU blake3 AND still refit.
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        let _ = cache
            .ensure_blas(&queue, 0x6000_1000, 2, &[make_geom()], 2, false, true)
            .expect("dynamic initial build");
        // Serial u64::MAX is never work_done -> models an in-flight unbounded compute shader.
        cache.record_gpu_write_unbounded(u64::MAX);
        let hashes_before_inflight = test_cpu_hash_calls();
        let (gens, written) = infer_geom_write_gens_with_work_done(
            &cache,
            &make_geom(),
            Some(0),
            |s| s != u64::MAX,
        );
        assert_eq!(
            test_cpu_hash_calls(),
            hashes_before_inflight,
            "in-flight unbounded write must skip CPU blake3 hashing"
        );
        assert_eq!(gens.vertex, BlasDepWriteGen::Unknown);
        assert_eq!(gens.index, BlasDepWriteGen::Unknown);
        assert!(written);

        let refits_before = cache.refitted();
        let skips_before = cache.refit_skipped();
        let _ = cache
            .ensure_blas(&queue, 0x6000_1000, 2, &[make_geom()], 2, true, true)
            .expect("dynamic refit under unbounded write");
        assert_eq!(
            cache.refitted(),
            refits_before + 1,
            "unbounded write must STILL force refit (zero shadow pops)"
        );
        assert_eq!(cache.refit_skipped(), skips_before);
        cache.flush_pending_builds();
    }
}

#[test]
fn decoded_immutable_perform_update_skips_refit_even_under_inflight_unbounded_gpu_writes() {
    use crate::metal::Metal;
    let Some(metal) = Metal::new().ok() else { return };
    let queue = metal.hw_rt_build_queue().expect("build queue");
    let dev = queue.device();
    if !dev.supportsFamily(MTLGPUFamily::Apple9) || !dev.supportsRaytracing() {
        return;
    }
    let verts: [f32; 9] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    let idxs: [u16; 3] = [0, 1, 2];
    let vbytes = unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), 36) };
    let ibytes = unsafe { std::slice::from_raw_parts(idxs.as_ptr().cast::<u8>(), 6) };
    let mut cache = metal.bvh_metal.borrow_mut();
    let (vbuf, ibuf) = cache
        .ensure_decoded_upload(&dev, 0xDEC0_DE01, vbytes, Some(ibytes))
        .expect("decoded upload");
    let ibuf = ibuf.expect("index upload");
    let make_geom = || LiveTriangleGeom {
        vertex: vbuf.as_ref(),
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 3,
        vertex_format: 30,
        index: Some((ibuf.as_ref(), 0)),
        index_stride: 2,
        index_count: 3,
        transform: None,
        opaque: true,
    };
    let _ = cache
        .ensure_blas(&queue, 0x7000_0000, 10, &[make_geom()], 10, false, true)
        .expect("initial decoded dynamic build");
    // Unbounded title compute shader is in flight — cannot address BareMetal's private decoded_uploads.
    cache.record_gpu_write_unbounded(u64::MAX);
    let skips_before = cache.refit_skipped();
    let refits_before = cache.refitted();
    let _ = cache
        .ensure_blas(&queue, 0x7000_0000, 10, &[make_geom()], 10, true, true)
        .expect("decoded PERFORM_UPDATE should strict_skip");
    assert_eq!(
        cache.refit_skipped(),
        skips_before + 1,
        "immutable decoded_uploads geometry is unreachable by title compute shaders and must strict_skip"
    );
    assert_eq!(cache.refitted(), refits_before);
    cache.flush_pending_builds();
}

#[test]
fn decoded_upload_lru_evicts_cold_entries_without_wiping_hot_meshlets() {
    use crate::metal::Metal;
    let Some(metal) = Metal::new().ok() else { return };
    let queue = metal.hw_rt_build_queue().expect("build queue");
    let dev = queue.device();
    let mut cache = metal.bvh_metal.borrow_mut();
    let idxs: [u16; 3] = [0, 1, 2];
    let ibytes = unsafe { std::slice::from_raw_parts(idxs.as_ptr().cast::<u8>(), 6) };
    for sig in 1..=16u64 {
        let _ = cache
            .ensure_decoded_index_upload(&dev, sig, ibytes, 3)
            .expect("upload");
    }
    // Touch sigs 1..=8 so they become hot; 9..=16 stay cold relative to 1..=8.
    for sig in 1..=8u64 {
        assert!(cache.get_decoded_index_upload(sig).is_some());
    }
    cache.evict_cold_decoded_index_uploads(16, usize::MAX);
    for sig in 1..=8u64 {
        assert!(
            cache.get_decoded_index_upload(sig).is_some(),
            "hot decoded index upload {sig} must survive LRU eviction"
        );
    }
    let evicted = (9..=16u64)
        .filter(|&sig| cache.get_decoded_index_upload(sig).is_none())
        .count();
    assert!(evicted >= 4, "at least 25% coldest entries should evict, got {evicted}");
}
