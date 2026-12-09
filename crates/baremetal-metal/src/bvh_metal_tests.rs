use super::*;

const INVALID: u32 = u32::MAX;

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

#[test]
fn maps_triangle_and_rejects_unsound_snapshots() {
    assert!(mode(None).is_none());
    assert!(mode(Some("0")).is_none());
    assert!(mode(Some("1")) == Some(Mode::Build));
    assert!(mode(Some("check")) == Some(Mode::Check));
    let mut bytes = tree();
    let shape = decode(Snapshot::read(&bytes, true).unwrap(), Mode::Check).unwrap();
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
        decode(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
        Some(Fallback::UnsupportedNode),
    );
    bytes[48] = 13;
    bytes[80..84].copy_from_slice(&1.0f32.to_le_bytes());
    assert_eq!(
        decode(Snapshot::read(&bytes, true).unwrap(), Mode::Check).err(),
        Some(Fallback::InvalidGeometry),
    );
    bytes[64..68].copy_from_slice(&13u32.to_le_bytes());
    assert_eq!(
        decode(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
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
    // New content hash for the same guest VA drops the stale entry and rebuilds.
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
    check_intersections(&queue, &bvh.structure, None);
    let mut scene = [0u8; 192];
    for (offset, value) in [
        (0, VERSION),
        (4, 2),
        (48, 14),
        (64, 1.0f32.to_bits()),
        (84, 1.0f32.to_bits()),
        (104, 1.0f32.to_bits()),
        (76, 2.0f32.to_bits()),
        (112, 0xff00_0007),
        (120, bvh.root),
        (124, 1),
    ] {
        scene[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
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
    check_intersections(&queue, &tlas.structure, Some(&bvh.structure));
    let descriptor = instance_record(&scene[64..], 0).unwrap();
    assert_eq!(descriptor.userID, 7);
    assert_eq!(descriptor.transformationMatrix.columns[3].x, 2.0);
}

/// Probe the structure built above with one hit and one miss using Metal's ray tracer.
fn check_intersections(
    queue: &CommandQueue,
    acceleration: &AccelerationStructure,
    instance_child: Option<&AccelerationStructure>,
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
    let expected_id = if instance_child.is_some() { 7 } else { 0 };
    assert_eq!(words, [expected_id, INVALID, 1.0f32.to_bits()]);
}
