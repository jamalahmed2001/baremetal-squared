//! Stage 3: Metal TLAS bind + RayQuery hit prove on Apple9.

use super::*;
use crate::bvh_decode::Mode;
use crate::bvh_metal::{
    async_rt_queue_enabled, infer_geom_write_gens_with_work_done, ir_as_slot_header, BvhBuilder,
    BvhMetalCache, BlasDepWriteGen, Fallback, LiveInstance, LiveTriangleGeom, MetalBvh,
    IR_AS_HEADER_BYTES, TOP_SLOTS, VRT1_HEADER_COUNT,
};
use std::rc::Rc;
use objc2::rc::Retained;
use crate::gfx::Heap;
use baremetal_backend::backend::{RootLayout, RootParam};
use baremetal_backend::resources::{HeapKind, ResourceBackend};
use baremetal_shader::emit::{USER_DATA_SPACE, USER_HW_RT_TLAS};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAttributeFormat, MTLGPUFamily, MTLResourceID, MTLResourceOptions, MTLResourceUsage,
};

const INVALID: u32 = u32::MAX;
const ENTRY: usize = 24;

fn tree() -> [u8; 256] {
    let mut bytes = [0u8; 256];
    for (offset, value) in [
        (0, crate::bvh_decode::BOTTOM_LEVEL | crate::bvh_decode::VERSION),
        (4, 3u32),
        (48, 13u32),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (i, word) in [24u32, INVALID, INVALID, INVALID].into_iter().enumerate() {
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

fn scene_two_instances(a: (u32, u32, u32, f32), b: (u32, u32, u32, f32)) -> Vec<u8> {
    let mut bytes = vec![0u8; 448];
    for (offset, value) in [
        (0, crate::bvh_decode::VERSION),
        (4, 6u32),
        (48, 13u32),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let box_off = 64;
    for (i, child) in [30u32, 46, INVALID, INVALID].into_iter().enumerate() {
        bytes[box_off + i * 4..box_off + i * 4 + 4].copy_from_slice(&child.to_le_bytes());
    }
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

fn resource_id(id: MTLResourceID) -> u64 {
    // SAFETY: MTLResourceID is one u64.
    unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
}

#[test]
fn hw_rt_two_instance_tlas_rayquery_hits_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let builder = match BvhBuilder::with_mode(&queue, Mode::Check) {
        Ok(b) => b,
        Err(Fallback::UnsupportedDevice) => {
            eprintln!("hardware ray tracing requires Apple9 or later");
            return;
        }
        Err(e) => panic!("BvhBuilder: {e:?}"),
    };

    let blas_a = builder.build_bottom(&tree()).unwrap();
    let blas_b = builder.build_bottom(&tree_shifted()).unwrap();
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

    metal.bvh_metal.borrow_mut().set_latest_tlas(0xDEAD, 1, tlas);

    let (bound, children, header, header_va) = metal.hw_rt_tlas_bind().expect("TLAS for bind");
    let id = resource_id(bound.gpuResourceID());
    assert_ne!(id, 0);
    assert_eq!(children.len(), 2);
    assert_eq!(header.gpuAddress(), header_va);

    // Header contract: +0 = tlas.gpuResourceID, +8 = contributions VA, +16..64 = 0.
    // SAFETY: shared CPU buffer just written by ensure_ir_as_header.
    let header_bytes = unsafe {
        std::slice::from_raw_parts(header.contents().as_ptr().cast::<u8>(), IR_AS_HEADER_BYTES)
    };
    let expect = ir_as_slot_header(id, header_va + IR_AS_HEADER_BYTES as u64);
    assert_eq!(header_bytes, &expect);

    // Resource heap with reserved slot at `count` (create_heap allocates count+1).
    let heap_slots = 4usize;
    let heap: Heap = metal.create_heap(HeapKind::Resource, heap_slots).unwrap();
    assert!(
        heap.buf().length() >= (heap_slots + 1) * ENTRY,
        "resource heap must reserve slot heap.count for IR AS"
    );
    let reserved = heap.count;
    assert_eq!(reserved, heap_slots);
    // SAFETY: reserved slot past game descriptors.
    unsafe {
        let p = heap.buf().contents().as_ptr().cast::<u64>().add(reserved * (ENTRY / 8));
        p.write(header_va);
        p.add(1).write(0);
        p.add(2).write(0);
    }

    // USER_HW_RT_TLAS receives the heap slot index (bvh.rs heap_handle STRUCTURE path).
    let offset = USER_HW_RT_TLAS as usize * 4;
    let mut scratch = vec![0u8; offset + 16];
    scratch[offset..offset + 4].copy_from_slice(&(reserved as u32).to_le_bytes());
    assert_eq!(
        u32::from_le_bytes(scratch[offset..offset + 4].try_into().unwrap()),
        reserved as u32
    );

    let layout = RootLayout {
        params: vec![RootParam::Constants {
            register: 0,
            space: USER_DATA_SPACE,
            dwords: (USER_HW_RT_TLAS + 1).next_multiple_of(4),
        }],
        bounds_checked: true,
        static_samplers: vec![],
        uses_hw_rt: true,
        tlas_root_offset: Some(USER_HW_RT_TLAS * 4),
        shader_hash: None,
    };
    assert!(layout.uses_hw_rt);
    assert_eq!(layout.tlas_root_offset, Some(USER_HW_RT_TLAS * 4));
    let pipeline = crate::metal::Pipeline(
        metal
            .dev
            .newComputePipelineStateWithFunction_error(
                &metal
                    .dev
                    .newLibraryWithSource_options_error(
                        &NSString::from_str("kernel void hw_rt_layout() {}"),
                        None,
                    )
                    .unwrap()
                    .newFunctionWithName(&NSString::from_str("hw_rt_layout"))
                    .unwrap(),
            )
            .unwrap(),
        None,
        layout.bounds_checked,
        layout.uses_hw_rt,
        layout.tlas_root_offset,
    );
    assert!(pipeline.3, "Pipeline.uses_hw_rt");
    assert_eq!(pipeline.4, Some(USER_HW_RT_TLAS * 4));

    // MSC-equivalent: heap entry → IRRaytracingAccelerationStructureGPUHeader → TLAS.
    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct VEntry { ulong va; ulong view; ulong meta; };
struct VAsRef { instance_acceleration_structure a; };
static inline instance_acceleration_structure heap_as(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return ((device VAsRef*)e->va)->a;
}
kernel void hw_rt_probe(constant uchar* heap [[buffer(0)]],
                        constant uint& slot [[buffer(2)]],
                        device uint *out [[buffer(1)]],
                        uint id [[thread_position_in_grid]]) {
    instance_acceleration_structure accel = heap_as(heap, slot);
    float xs[3] = {0.25f, 3.25f, 10.0f};
    ray r;
    r.origin = float3(xs[id], 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[id * 2] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    out[id * 2 + 1] = as_type<uint>(hit.distance);
}
"#,
    );
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("hw_rt_probe"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(24, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let slot_buf = metal
        .dev
        .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // SAFETY: shared buffer for the reserved slot index.
    unsafe {
        slot_buf.contents().as_ptr().cast::<u32>().write(reserved as u32);
    }
    let cb = queue.commandBuffer().unwrap();
    let encoder = cb.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pso);
    // SAFETY: bindings match the kernel; out holds six words.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(heap.buf()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(&slot_buf), 0, 2);
    }
    encoder.useResource_usage(ProtocolObject::from_ref(&*header), MTLResourceUsage::Read);
    encoder.useResource_usage(ProtocolObject::from_ref(&*bound), MTLResourceUsage::Read);
    for child in &children {
        encoder.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
    }
    let size = MTLSize {
        width: 3,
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
    // SAFETY: GPU finished; six u32 results.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 6) };
    assert_eq!(words[0], 7, "instance A hit id");
    assert_eq!(words[1], 1.0f32.to_bits(), "instance A RayT");
    assert_eq!(words[2], 9, "instance B hit id");
    assert_eq!(words[3], 1.0f32.to_bits(), "instance B RayT");
    assert_eq!(words[4], INVALID, "miss InstanceID");
    println!(
        "hw_rt Apple9 IR-header+heap hits: InstanceID=[{}, {}, miss] RayT=[{}, {}, {}] tlas_id={id:#x} slot={reserved} header_va={header_va:#x} uses_hw_rt={}",
        words[0],
        words[2],
        f32::from_bits(words[1]),
        f32::from_bits(words[3]),
        f32::from_bits(words[5]),
        pipeline.3,
    );
}

#[test]
fn hw_rt_live_blas_tlas_feed_rayquery_hits_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }

    // Unit square in XY at z=0: (0,0,0)-(1,0,0)-(0,1,0)-(1,1,0), two triangles.
    let verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 1, 3, 2];
    let vbuf = upload_bytes(&metal.dev, &verts);
    let ibuf = upload_bytes(&metal.dev, &indices);

    let geom = LiveTriangleGeom {
        vertex: &vbuf,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 4,
        vertex_format: MTLAttributeFormat::Float3.0 as u32,
        index: Some((&ibuf, 0)),
        index_stride: 4,
        index_count: 6,
        transform: None,
        opaque: true,
    };
    {
        let mut cache = metal.bvh_metal.borrow_mut();
        cache
            .ensure_blas(&queue, 0xB100, 1, &[geom], 0, false, false)
            .expect("live BLAS");
        let instances = [
            LiveInstance {
                transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                instance_id: 7,
                mask: 0xff,
                contribution: 0,
                flags: 0,
                blas_va: 0xB100,
            },
            LiveInstance {
                transform: [[1.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                instance_id: 9,
                mask: 0xff,
                contribution: 0,
                flags: 0,
                blas_va: 0xB100,
            },
        ];
        cache
            .ensure_tlas(&queue, 0xC000, 2, &instances)
            .expect("live TLAS");
        assert!(cache.has_blas(0xB100));
        assert!(!cache.has_blas(0xDEAD));
        assert_eq!(cache.blas_is_dynamic(0xB100), Some(false), "static BLAS");
        assert_eq!(cache.blas_is_dynamic(0xDEAD), None);
        let (blas_live, tlas_live, tlas_instances, tlas_max, aliases) = cache.feed_stats();
        assert_eq!(blas_live, 1);
        assert_eq!(tlas_live, 1);
        assert_eq!(tlas_instances, 2);
        assert_eq!(tlas_max, 2);
        assert_eq!(aliases, 0);
    }

    assert_eq!(metal.hw_rt_feed_stats(), (1, 1, 2, 2, 0));
    assert!(metal.hw_rt_has_blas(0xB100));
    assert_eq!(metal.hw_rt_blas_is_dynamic(0xB100), Some(false));
    let (bound, children, _header, _header_va) = metal.hw_rt_tlas_bind().expect("TLAS for bind");
    assert_ne!(resource_id(bound.gpuResourceID()), 0);
    assert_eq!(children.len(), 1);

    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void hw_rt_live(instance_acceleration_structure accel [[buffer(0)]],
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
    out[id * 2] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    out[id * 2 + 1] = as_type<uint>(hit.distance);
}
"#,
    );
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("hw_rt_live"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(24, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = queue.commandBuffer().unwrap();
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
        width: 3,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreads_threadsPerThreadgroup(size, size);
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
    // SAFETY: GPU finished.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 6) };
    assert_eq!(words[0], 7, "live instance A InstanceID");
    assert_eq!(words[1], 1.0f32.to_bits(), "live instance A RayT");
    assert_eq!(words[2], 9, "live instance B InstanceID");
    assert_eq!(words[3], 1.0f32.to_bits(), "live instance B RayT");
    assert_eq!(words[4], INVALID, "miss InstanceID");
    println!(
        "hw_rt live feed hits: InstanceID=[{}, {}, miss] RayT=[{}, {}, {}]",
        words[0],
        words[2],
        f32::from_bits(words[1]),
        f32::from_bits(words[3]),
        f32::from_bits(words[5]),
    );
}

fn upload_bytes<T>(
    dev: &ProtocolObject<dyn MTLDevice>,
    records: &[T],
) -> objc2::rc::Retained<ProtocolObject<dyn MTLBuffer>> {
    // SAFETY: contiguous POD upload into a shared Metal buffer.
    unsafe {
        dev.newBufferWithBytes_length_options(
            std::ptr::NonNull::from(records).cast(),
            std::mem::size_of_val(records),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .expect("upload")
}

fn unit_quad_buffers(
    metal: &crate::metal::Metal,
) -> (
    objc2::rc::Retained<ProtocolObject<dyn MTLBuffer>>,
    objc2::rc::Retained<ProtocolObject<dyn MTLBuffer>>,
) {
    let verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 1, 3, 2];
    (upload_bytes(&metal.dev, &verts), upload_bytes(&metal.dev, &indices))
}

fn live_quad<'a>(
    vbuf: &'a ProtocolObject<dyn MTLBuffer>,
    ibuf: &'a ProtocolObject<dyn MTLBuffer>,
) -> LiveTriangleGeom<'a> {
    LiveTriangleGeom {
        vertex: vbuf,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 4,
        vertex_format: MTLAttributeFormat::Float3.0 as u32,
        index: Some((ibuf, 0)),
        index_stride: 4,
        index_count: 6,
        transform: None,
        opaque: true,
    }
}

fn identity_instance(id: u32, blas_va: u64, tx: f32) -> LiveInstance {
    LiveInstance {
        transform: [[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        instance_id: id,
        mask: 0xff,
        contribution: 0,
        flags: 0,
        blas_va,
    }
}

#[test]
fn hw_rt_chained_blas_alias_survives_root_eviction_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xA000, 1, &[geom], 0, false, false)
        .expect("root BLAS A");
    cache.copy_guest_as(0xB000, 0xA000);
    cache.copy_guest_as(0xC000, 0xB000);
    assert!(cache.has_blas(0xA000));
    assert!(cache.has_blas(0xB000));
    assert!(cache.has_blas(0xC000));
    let (_live, _tlas, _inst, _max, aliases) = cache.feed_stats();
    assert!(aliases >= 2, "B and C should be aliases of A, got {aliases}");

    // Evict/overwrite root A while chained aliases B→C keep the shared Metal AS.
    cache.drop_blas_for_test(0xA000);
    assert!(!cache.has_blas(0xA000));
    assert!(cache.has_blas(0xC000), "C must survive after A is dropped");

    let instances = [identity_instance(7, 0xC000, 0.0)];
    cache
        .ensure_tlas(&queue, 0xD000, 1, &instances)
        .expect("TLAS via chained alias C");
    cache.flush_pending_builds();
    let (bound, children) = {
        let key = cache.latest_top.expect("latest");
        let tlas = cache.top.get(&key).expect("tlas");
        (tlas.structure.clone(), tlas.children.clone())
    };
    drop(cache);

    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void hw_rt_alias(instance_acceleration_structure accel [[buffer(0)]],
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
        .newFunctionWithName(&NSString::from_str("hw_rt_alias"))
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
    assert_eq!(words[0], 7, "chained alias C must still hit on Apple9 RT cores");
    assert_eq!(words[1], 1.0f32.to_bits());
}

#[test]
fn hw_rt_batched_async_blas_tlas_rayquery_hits_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf_a, ibuf_a) = unit_quad_buffers(&metal);
    let (vbuf_b, ibuf_b) = unit_quad_buffers(&metal);
    let geom_a = live_quad(&vbuf_a, &ibuf_a);
    let geom_b = live_quad(&vbuf_b, &ibuf_b);

    let (bound, children) = {
        let mut cache = metal.bvh_metal.borrow_mut();
        cache
            .ensure_blas(&queue, 0xB100, 1, &[geom_a], 0, false, false)
            .expect("batched BLAS A");
        assert!(
            cache.has_pending_builds(),
            "BLAS A must stay on the open batched CB (no sync wait)"
        );
        cache
            .ensure_blas(&queue, 0xB200, 2, &[geom_b], 0, false, false)
            .expect("batched BLAS B");
        assert!(
            cache.has_pending_builds(),
            "0 sync waits between BLASes; still one pending CB"
        );
        let instances = [
            identity_instance(7, 0xB100, 0.0),
            identity_instance(9, 0xB200, 3.0),
        ];
        cache
            .ensure_tlas(&queue, 0xC000, 3, &instances)
            .expect("batched TLAS");
        assert!(cache.has_pending_builds(), "TLAS joins the same batched CB");
        // Single flush before any RayQuery CB on this queue (no waitUntilCompleted).
        cache.flush_pending_builds();
        assert!(!cache.has_pending_builds());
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
kernel void hw_rt_batched(instance_acceleration_structure accel [[buffer(0)]],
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
    out[id * 2] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    out[id * 2 + 1] = as_type<uint>(hit.distance);
}
"#,
    );
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("hw_rt_batched"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(24, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = queue.commandBuffer().unwrap();
    let encoder = cb.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pso);
    // SAFETY: bindings match the kernel; same queue as the flushed AS builds.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(&bound), 0);
        encoder.setBuffer_offset_atIndex(Some(&out), 0, 1);
    }
    for child in &children {
        encoder.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
    }
    encoder.useResource_usage(ProtocolObject::from_ref(&*bound), MTLResourceUsage::Read);
    let size = MTLSize {
        width: 3,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreads_threadsPerThreadgroup(size, size);
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
    // SAFETY: GPU finished; six u32 results.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 6) };
    assert_eq!(words[0], 7, "batched instance A InstanceID");
    assert_eq!(words[1], 1.0f32.to_bits(), "batched instance A RayT");
    assert_eq!(words[2], 9, "batched instance B InstanceID");
    assert_eq!(words[3], 1.0f32.to_bits(), "batched instance B RayT");
    assert_eq!(words[4], INVALID, "miss InstanceID");
    println!(
        "hw_rt batched async hits: InstanceID=[{}, {}, miss] RayT=[{}, {}, {}]",
        words[0],
        words[2],
        f32::from_bits(words[1]),
        f32::from_bits(words[3]),
        f32::from_bits(words[5]),
    );
}

#[test]
fn hw_rt_world_tlas_keeps_highest_instance_count() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xB100, 1, &[geom], 0, false, false)
        .expect("BLAS");

    let world = [
        identity_instance(7, 0xB100, 0.0),
        identity_instance(9, 0xB100, 3.0),
    ];
    cache
        .ensure_tlas(&queue, 0xC100, 1, &world)
        .expect("world TLAS");
    let (_, _, instances_after_world, max_after_world, _) = cache.feed_stats();
    assert_eq!(instances_after_world, 2);
    assert_eq!(max_after_world, 2);

    let shadow = [identity_instance(1, 0xB100, 0.0)];
    cache
        .ensure_tlas(&queue, 0xC200, 2, &shadow)
        .expect("shadow TLAS");
    let (_, tlas_live, instances, tlas_max, _) = cache.feed_stats();
    assert_eq!(tlas_live, 2, "both TLASes stay cached");
    assert_eq!(
        instances, 2,
        "latest_tlas must keep the 2-instance world TLAS, not the 1-instance shadow"
    );
    assert_eq!(tlas_max, 2);
    assert_eq!(
        cache.latest_top,
        Some((0xC100, 1)),
        "USER_HW_RT_TLAS stays on the world TLAS"
    );
}

#[test]
fn hw_rt_async_rt_queue_early_flush_cross_queue_parity_on_apple9() {
    // Prefer early-flush assertions when a_async_rt_queue_overlap latched the OnceLock ON.
    let async_on = async_rt_queue_enabled();
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let build_q = metal.hw_rt_build_queue().expect("dedicated build queue");
    let gfx_q = metal.dev.newCommandQueue().expect("graphics queue");
    assert!(
        !std::ptr::eq(Retained::as_ptr(&build_q), Retained::as_ptr(&gfx_q)),
        "AS builds must use a secondary MTLCommandQueue distinct from graphics"
    );

    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let serial_before = metal.bvh_metal.borrow().build_serial();
    metal
        .hw_rt_ensure_blas(0xF300, 1, &[geom], 0x51C, false, false)
        .expect("BLAS on build_queue");
    let instances = [identity_instance(21, 0xF300, 0.0)];
    metal
        .hw_rt_ensure_tlas(0xF400, 1, &instances)
        .expect("TLAS on build_queue");
    if async_on {
        assert!(
            metal.bvh_metal.borrow().has_pending_builds(),
            "ASYNC_RT_QUEUE defers AS commit from ensure_tlas to drain-batch flush"
        );
        metal.hw_rt_flush_async_builds();
        assert!(
            !metal.bvh_metal.borrow().has_pending_builds(),
            "hw_rt_flush_async_builds must commit the AS CB once per drain"
        );
        assert!(
            metal.bvh_metal.borrow().build_serial() > serial_before,
            "drain-batch flush must signal build_event"
        );
    } else {
        metal.bvh_metal.borrow_mut().flush_pending_builds();
    }
    let (event, val) = metal.hw_rt_sync_event().expect("build sync event");
    assert!(val > 0, "sync serial must be non-zero after AS commit");

    let (bound, children, _header, _header_va) = metal.hw_rt_tlas_bind().expect("TLAS bind");
    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void hw_rt_async_overlap(instance_acceleration_structure accel [[buffer(0)]],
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
        .newFunctionWithName(&NSString::from_str("hw_rt_async_overlap"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // Trace on the graphics queue while AS completed on build_queue (MTLSharedEvent order).
    let cb = gfx_q.commandBuffer().unwrap();
    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), val);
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
    assert_eq!(words[0], 21, "async overlap cross-queue must match InstanceID");
    assert_eq!(words[1], 1.0f32.to_bits(), "RayT parity vs same-queue path");
    println!(
        "hw_rt async RT queue overlap: InstanceID={} RayT={} serial={val} async={}",
        words[0],
        f32::from_bits(words[1]),
        async_on,
    );
}

#[test]
fn hw_rt_cross_queue_build_sync_event_rayquery_hits_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    metal
        .hw_rt_ensure_blas(0xF100, 1, &[geom], 0x51C, false, false)
        .expect("BLAS on build_queue");
    let instances = [identity_instance(11, 0xF100, 0.0)];
    metal
        .hw_rt_ensure_tlas(0xF200, 1, &instances)
        .expect("TLAS on build_queue");
    // Flush signals MTLSharedEvent on build_queue (no CPU wait).
    metal.bvh_metal.borrow_mut().flush_pending_builds();
    let (event, val) = metal.hw_rt_sync_event().expect("build sync event");
    assert!(val > 0, "flush must signal a non-zero serial");

    let (bound, children, _header, _header_va) = metal.hw_rt_tlas_bind().expect("TLAS bind");
    // Trace on a *separate* MTLCommandQueue, GPU-waiting on the build event.
    let trace_queue = metal.dev.newCommandQueue().expect("trace queue");
    let shader = NSString::from_str(
        r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void hw_rt_xqueue(instance_acceleration_structure accel [[buffer(0)]],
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
        .newFunctionWithName(&NSString::from_str("hw_rt_xqueue"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = trace_queue.commandBuffer().unwrap();
    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), val);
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
    assert_eq!(words[0], 11, "cross-queue sync must see the built TLAS hit");
    assert_eq!(words[1], 1.0f32.to_bits(), "RayT");
    println!(
        "hw_rt cross-queue sync: InstanceID={} RayT={} serial={val}",
        words[0],
        f32::from_bits(words[1]),
    );
}

#[test]
fn hw_rt_static_blas_geom_sig_dedup_skips_rebuild_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let sig = 0xA11CEu64;
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xD100, 1, &[geom], sig, false, false)
        .expect("first static BLAS");
    assert_eq!(cache.built(), 1);
    assert_eq!(cache.deduped(), 0);

    // Same dest VA + geometry signature, different content_hash, static (!is_update): skip rebuild.
    let geom = live_quad(&vbuf, &ibuf);
    cache
        .ensure_blas(&queue, 0xD100, 99, &[geom], sig, false, false)
        .expect("deduped static BLAS");
    assert_eq!(cache.built(), 1, "static geom-sig hit must not rebuild");
    assert_eq!(cache.deduped(), 1);
    assert_eq!(cache.cached(), 1);
}

#[test]
fn hw_rt_tlas_identical_instance_desc_dedup_skips_rebuild_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xD200, 1, &[geom], 0xA11CE, false, false)
        .expect("static BLAS");
    let instances = [identity_instance(7, 0xD200, 0.0)];
    let tlas1 = cache
        .ensure_tlas(&queue, 0xE200, 1, &instances)
        .expect("first TLAS");
    let rid1 = resource_id(tlas1.structure.gpuResourceID());
    let built_after_first = cache.built();
    let refit_after_first = cache.refitted();
    assert_eq!(cache.tlas_deduped(), 0);
    cache.flush_pending_builds();

    // Same Metal instance descs + BLAS generation/RID, different content_hash (FEED_BLAS_EPOCH style):
    // must reuse the live Metal TLAS and skip the GPU build encoder entirely.
    let tlas2 = cache
        .ensure_tlas(&queue, 0xE200, 99, &instances)
        .expect("deduped TLAS");
    let rid2 = resource_id(tlas2.structure.gpuResourceID());
    assert_eq!(rid1, rid2, "deduped TLAS must keep the same Metal AS resource");
    assert_eq!(cache.built(), built_after_first, "dedup must not count a fresh build");
    assert_eq!(cache.refitted(), refit_after_first, "dedup must not count a TLAS rebuild");
    assert_eq!(cache.tlas_deduped(), 1);
    assert!(
        !cache.has_pending_builds(),
        "identical TLAS inputs must not open a GPU AS build"
    );

    // Transform change must rebuild (break-and-revert: fingerprint includes descriptor bytes).
    let moved = [identity_instance(7, 0xD200, 1.5)];
    let tlas3 = cache
        .ensure_tlas(&queue, 0xE200, 100, &moved)
        .expect("moved TLAS");
    let rid3 = resource_id(tlas3.structure.gpuResourceID());
    assert_ne!(rid1, rid3, "changed instance desc must allocate a new ring slot AS");
    assert_eq!(cache.tlas_deduped(), 1);
    assert_eq!(cache.refitted(), refit_after_first + 1);
    assert!(cache.has_pending_builds());
    cache.flush_pending_builds();
}

#[test]
fn hw_rt_allow_update_and_repeated_perform_update_same_hash_refit_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let sig = 0xBEEFu64;
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xE100, 1, &[geom], sig, false, true)
        .expect("base BLAS");
    assert_eq!(cache.built(), 1);

    // ALLOW_UPDATE dynamic rebuilds must not return a stale static cache hit even with same hash/sig.
    let geom = live_quad(&vbuf, &ibuf);
    cache
        .ensure_blas(&queue, 0xE100, 1, &[geom], sig, false, true)
        .expect("ALLOW_UPDATE dynamic rebuild");
    assert_eq!(cache.built(), 2, "ALLOW_UPDATE rebuild must not dedup");
    assert_eq!(cache.deduped(), 0);

    // Repeated PERFORM_UPDATE with IDENTICAL content_hash (real game `content_hash_blas`):
    // 1. When vertex bytes change (GPU skinning), every frame must refit into a distinct ring slot.
    // 2. When vertex/index data is genuinely untouched, PERFORM_UPDATE skips cleanly and keeps RID.
    let v_gpu = vbuf.gpuAddress();
    let v_len = vbuf.length() as u64;
    let mut prev_rid = 0u64;
    for frame in 0..4 {
        // Skinning write: completable serial + mutated verts (digest change forces refit).
        unsafe {
            vbuf.contents().as_ptr().cast::<f32>().write(frame as f32 * 0.1);
        }
        cache.record_gpu_write_span(v_gpu, v_gpu + v_len, 1);
        let geom = live_quad(&vbuf, &ibuf);
        let bvh = cache
            .ensure_blas(&queue, 0xE100, 3, &[geom], sig, true, true)
            .expect("PERFORM_UPDATE refit");
        let rid = resource_id(bvh.structure.gpuResourceID());
        assert_ne!(rid, prev_rid, "frame {frame}: refit must target a distinct ring slot");
        prev_rid = rid;
    }
    assert_eq!(cache.built(), 2, "PERFORM_UPDATE must not trigger full builds");
    assert_eq!(cache.refitted(), 4, "every written PERFORM_UPDATE frame must refit");
    // Unchanged PERFORM_UPDATE with quiescent overlapping write still skips (matching digest).
    cache.record_gpu_write_span(v_gpu, v_gpu + v_len, 1);
    let geom = live_quad(&vbuf, &ibuf);
    let bvh_skip = cache
        .ensure_blas(&queue, 0xE100, 3, &[geom], sig, true, true)
        .expect("unchanged PERFORM_UPDATE skip");
    assert_eq!(resource_id(bvh_skip.structure.gpuResourceID()), prev_rid);
    assert_eq!(cache.refit_skipped(), 1);
    assert_eq!(cache.refitted(), 4);
    assert_eq!(cache.deduped(), 0);
    assert_eq!(
        cache.blas_is_dynamic(0xE100),
        Some(true),
        "ALLOW_UPDATE/PERFORM_UPDATE BLAS must report dynamic"
    );
    assert_eq!(cache.blas_is_dynamic(0xDEAD), None);
}

#[test]
fn hw_rt_dynamic_blas_skips_when_pool_poisoned_but_bytes_unchanged_on_apple9() {
    // Hypothesis B: pool-scoped watermark sets written_since every frame for a representative
    // dynamic BLAS, but quiescent matching digests must still strict_skip; a real byte edit refits.
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let v_gpu = vbuf.gpuAddress();
    let v_len = vbuf.length() as u64;
    let sig = 0xB0B0u64;
    const VA: u64 = 0xE200;
    const HASH: u64 = 9;
    let mut cache = metal.bvh_metal.borrow_mut();
    let geom = live_quad(&vbuf, &ibuf);
    cache
        .ensure_blas(&queue, VA, HASH, &[geom], sig, false, true)
        .expect("seed dynamic BLAS");

    // Frame loop: writer names the whole vertex pool (completable serial), geometry bytes untouched.
    for frame in 0..3u32 {
        cache.record_gpu_write_unbounded_pools(&[(v_gpu, v_gpu + v_len)], 1);
        let (gens, written) =
            infer_geom_write_gens_with_work_done(&cache, &live_quad(&vbuf, &ibuf), Some(0), |_| true);
        assert!(written, "frame {frame}: pool poison must set written_since");
        assert!(
            matches!(gens.vertex, BlasDepWriteGen::Known(_)),
            "frame {frame}: quiescent pool poison must still yield Known vertex digest"
        );
        let skips_before = cache.refit_skipped();
        let refits_before = cache.refitted();
        cache
            .ensure_blas(&queue, VA, HASH, &[live_quad(&vbuf, &ibuf)], sig, true, true)
            .expect("unchanged perform update");
        assert_eq!(
            cache.refit_skipped(),
            skips_before + 1,
            "frame {frame}: unchanged dynamic BLAS must skip despite pool poison"
        );
        assert_eq!(cache.refitted(), refits_before);
    }

    // Touched geometry under the same pool poison must refit.
    unsafe {
        vbuf.contents().as_ptr().cast::<f32>().write(2.0);
    }
    cache.record_gpu_write_unbounded_pools(&[(v_gpu, v_gpu + v_len)], 1);
    let skips = cache.refit_skipped();
    let refits = cache.refitted();
    cache
        .ensure_blas(&queue, VA, HASH, &[live_quad(&vbuf, &ibuf)], sig, true, true)
        .expect("mutated perform update");
    assert_eq!(cache.refitted(), refits + 1, "mutated dynamic BLAS must refit");
    assert_eq!(cache.refit_skipped(), skips);

    // Separate buffers (no prior non-zero serial): mark-0 write → Unknown → refit.
    let (vbuf0, ibuf0) = unit_quad_buffers(&metal);
    let v0 = vbuf0.gpuAddress();
    let v0_len = vbuf0.length() as u64;
    const VA_MARK0: u64 = 0xE210;
    cache
        .ensure_blas(
            &queue,
            VA_MARK0,
            HASH,
            &[live_quad(&vbuf0, &ibuf0)],
            sig + 1,
            false,
            true,
        )
        .expect("seed mark0 BLAS");
    cache.record_gpu_write_unbounded_pools(&[(v0, v0 + v0_len)], 0);
    let (mark0_gens, _) = infer_geom_write_gens_with_work_done(
        &cache,
        &live_quad(&vbuf0, &ibuf0),
        Some(0),
        |_| true,
    );
    assert_eq!(
        mark0_gens.vertex,
        BlasDepWriteGen::Unknown,
        "mark-0 overlapping write must keep vertex write-gen Unknown"
    );
    let skips = cache.refit_skipped();
    let refits = cache.refitted();
    cache
        .ensure_blas(
            &queue,
            VA_MARK0,
            HASH,
            &[live_quad(&vbuf0, &ibuf0)],
            sig + 1,
            true,
            true,
        )
        .expect("mark-0 unknown perform update");
    assert_eq!(cache.refitted(), refits + 1, "mark-0 writer must fail closed and refit");
    assert_eq!(cache.refit_skipped(), skips);
    cache.flush_pending_builds();
}

#[test]
fn hw_rt_blas_refit_and_tlas_pool_keep_allocated_size_flat_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }

    // Movable triangle: vertices updated in-place each iteration (skinned/dynamic path).
    let mut verts: [[f32; 3]; 3] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let vbuf = upload_bytes(&metal.dev, &verts);
    let indices: [u32; 3] = [0, 1, 2];
    let ibuf = upload_bytes(&metal.dev, &indices);

    let write_verts = |vbuf: &ProtocolObject<dyn MTLBuffer>, verts: &[[f32; 3]; 3]| {
        // SAFETY: shared buffer; CPU write before AS encode.
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of_val(verts),
            );
        }
    };

    {
        let geom = LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTLAttributeFormat::Float3.0 as u32,
            index: Some((&ibuf, 0)),
            index_stride: 4,
            index_count: 3,
            opaque: true,
            transform: None,
        };
        let mut cache = metal.bvh_metal.borrow_mut();
        cache
            .ensure_blas(&queue, 0xA100, 1, &[geom], 0x51C, false, true)
            .expect("initial BLAS");
        let instances = [identity_instance(42, 0xA100, 0.0)];
        cache
            .ensure_tlas(&queue, 0xA200, 1, &instances)
            .expect("initial TLAS");
        cache.flush_pending_builds();
    }

    // Drain any first-build autoreleases; sample steady-state baseline once the 8-slot ring is warm.
    let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
    let mut baseline = metal.dev.currentAllocatedSize();
    let mut peak_delta = 0usize;

    for i in 0..200u64 {
        // Slide the triangle +3 on X each update so RayQuery can prove the new position.
        let tx = (i % 50) as f32 * 0.05;
        verts[0][0] = tx;
        verts[1][0] = tx + 1.0;
        verts[2][0] = tx;
        write_verts(&vbuf, &verts);

        let geom = LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: MTLAttributeFormat::Float3.0 as u32,
            index: Some((&ibuf, 0)),
            index_stride: 4,
            index_count: 3,
            opaque: true,
            transform: None,
        };
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            cache
                .ensure_blas(&queue, 0xA100, 2, &[geom], 0x51C, true, true)
                .expect("BLAS refit");
            let instances = [identity_instance(42, 0xA100, 0.0)];
            cache
                .ensure_tlas(&queue, 0xA200, 2 + i, &instances)
                .expect("TLAS pool update");
            cache.flush_pending_builds();
        }
        // Keep the GPU from queuing unbounded CBs; wait every few iters.
        if i % 8 == 7 {
            let cb = queue.commandBuffer().unwrap();
            cb.commit();
            cb.waitUntilCompleted();
        }
        if i == TLAS_RING as u64 {
            let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
            baseline = metal.dev.currentAllocatedSize();
        } else if i > TLAS_RING as u64 + 1 {
            let now = metal.dev.currentAllocatedSize();
            let delta = now.saturating_sub(baseline);
            peak_delta = peak_delta.max(delta);
            assert!(
                delta < 8 * 1024 * 1024,
                "iter {i}: currentAllocatedSize grew by {delta} (baseline={baseline}, now={now}); expected flat < 8 MiB"
            );
        }
    }

    assert!(
        metal.bvh_metal.borrow().refitted() >= 200,
        "expected ≥200 in-place BLAS/TLAS updates, got {}",
        metal.bvh_metal.borrow().refitted()
    );
    assert_eq!(
        metal.bvh_metal.borrow().built(),
        2,
        "only the initial BLAS+TLAS should allocate (built={})",
        metal.bvh_metal.borrow().built()
    );

    // Prove Apple9 RT cores see the triangle at its last moved position.
    let last_tx = ((200u64 - 1) % 50) as f32 * 0.05;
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
kernel void hw_rt_refit_probe(instance_acceleration_structure accel [[buffer(0)]],
                              constant float& hit_x [[buffer(1)]],
                              device uint *out [[buffer(2)]]) {
    ray r;
    r.origin = float3(hit_x + 0.25f, 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[0] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    // Miss probe: old origin (pre-move) must not hit.
    ray miss;
    miss.origin = float3(0.25f, 0.25f, 1.0f);
    miss.direction = float3(0, 0, -1);
    miss.min_distance = 0.0f;
    miss.max_distance = 10.0f;
    auto miss_hit = tester.intersect(miss, accel);
    out[1] = miss_hit.type == intersection_type::triangle ? 1u : 0u;
}
"#,
    );
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("hw_rt_refit_probe"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let hit_x = metal
        .dev
        .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // SAFETY: shared constant for the moved hit X.
    unsafe {
        hit_x.contents().as_ptr().cast::<f32>().write(last_tx);
    }
    // Only assert miss-at-origin when the triangle has actually moved away.
    let expect_miss_at_origin = last_tx > 0.5;
    let cb = queue.commandBuffer().unwrap();
    let encoder = cb.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pso);
    // SAFETY: bindings match the kernel.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(&bound), 0);
        encoder.setBuffer_offset_atIndex(Some(&hit_x), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(&out), 0, 2);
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
    assert_eq!(words[0], 42, "RayQuery must hit the refitted triangle at its new position");
    if expect_miss_at_origin {
        assert_eq!(words[1], 0, "old origin must miss after the triangle moved");
    }
    println!(
        "hw_rt BLAS refit+TLAS pool flat: peak_delta={peak_delta} baseline={baseline} last_tx={last_tx} hit_id={} old_origin_hit={}",
        words[0], words[1]
    );
}

#[test]
fn hw_rt_vrt1_nine_slot_header_vas_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    metal
        .hw_rt_ensure_vrt1_slots()
        .expect("VRT1 slot table");
    let vas = metal.hw_rt_vrt1_header_vas();
    assert_eq!(vas.len(), VRT1_HEADER_COUNT);
    assert!(vas.iter().all(|&v| v != 0), "all 9 header VAs must be live: {vas:?}");
    for i in 1..VRT1_HEADER_COUNT {
        assert_eq!(
            vas[i],
            vas[0] + (i * IR_AS_HEADER_BYTES) as u64,
            "headers are packed 64 B apart"
        );
    }
    // Slot 0 header names the empty TLAS resource id (non-zero).
    let rid = {
        let cache = metal.bvh_metal.borrow();
        let buf = cache.vrt1_headers_for_test().expect("vrt1 headers");
        // SAFETY: shared buffer CPU mapping; first 8 bytes are accelerationStructureID.
        let mut words = [0u8; 8];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents().as_ptr().cast::<u8>(), words.as_mut_ptr(), 8);
        }
        u64::from_le_bytes(words)
    };
    assert_ne!(rid, 0, "slot 0 empty TLAS header must carry a Metal resource id");
}

#[test]
fn hw_rt_vrt1_tlas_slot_ring_assigns_1_through_8_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    metal.hw_rt_ensure_vrt1_slots().expect("VRT1 slots");
    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let geom = live_quad(&vbuf, &ibuf);
    let mut cache = metal.bvh_metal.borrow_mut();
    cache
        .ensure_blas(&queue, 0xB100, 1, &[geom], 0, false, false)
        .expect("BLAS");

    let mut seen = [false; VRT1_HEADER_COUNT];
    for i in 0..TOP_SLOTS {
        let guest = 0xC100 + i as u64 * 0x100;
        let inst = [identity_instance(i as u32 + 1, 0xB100, i as f32)];
        cache
            .ensure_tlas(&queue, guest, i as u64 + 1, &inst)
            .expect("TLAS");
        let slot = cache.tlas_slot(guest).expect("slot assigned");
        assert!((1..=TOP_SLOTS as u32).contains(&slot), "slot={slot}");
        assert!(!seen[slot as usize], "duplicate slot {slot}");
        seen[slot as usize] = true;
    }
    assert_eq!(seen.iter().filter(|&&s| s).count(), TOP_SLOTS);
    let vas = cache.vrt1_header_vas();
    assert!(vas[0] != 0 && vas[1] != 0);
    // Re-query through the Metal wrapper after drop(cache).
    drop(cache);
    assert_eq!(metal.hw_rt_tlas_slot(0xC100), Some(1));
}

/// Live-shaped soak: 5 TLASes/frame × 300 frames with instance-count jitter 1700..1850
/// plus BLAS refits. `currentAllocatedSize` must stay flat after warmup (the v77 +6 GB/64f leak).
#[test]
fn hw_rt_five_tlas_jitter_instances_keep_allocated_size_flat_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }

    const TLAS_COUNT: usize = 5;
    const FRAMES: u64 = 300;
    const BLAS_COUNT: usize = 8;
    const INST_LO: usize = 1700;
    const INST_HI: usize = 1850;

    let (vbuf, ibuf) = unit_quad_buffers(&metal);
    let mut verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    // Movable verts for PERFORM_UPDATE refits (skinned path).
    let dyn_vbuf = upload_bytes(&metal.dev, &verts);

    let blas_vas: [u64; BLAS_COUNT] =
        std::array::from_fn(|i| 0xB000 + (i as u64) * 0x100);
    let tlas_vas: [u64; TLAS_COUNT] =
        std::array::from_fn(|i| 0xE000 + (i as u64) * 0x100);

    {
        let mut cache = metal.bvh_metal.borrow_mut();
        for (i, &va) in blas_vas.iter().enumerate() {
            let geom = live_quad(&vbuf, &ibuf);
            cache
                .ensure_blas(&queue, va, 1, &[geom], 0x51C0 + i as u64, false, true)
                .expect("warmup BLAS");
        }
        // Fill every TLAS_RING slot at max instance count so steady-state never grows.
        // Per-ring translation so Metal instance descs differ (input-fp dedup must not skip slots).
        let mut instances = Vec::with_capacity(INST_HI);
        for ring_i in 0..TLAS_RING as u64 {
            for t in 0..TLAS_COUNT {
                instances.clear();
                for i in 0..INST_HI {
                    let blas = blas_vas[i % BLAS_COUNT];
                    instances.push(identity_instance(
                        i as u32,
                        blas,
                        (i % 64) as f32 * 0.01 + ring_i as f32,
                    ));
                }
                cache
                    .ensure_tlas(&queue, tlas_vas[t], 1 + ring_i, &instances)
                    .expect("warmup TLAS");
            }
            cache.flush_pending_builds();
        }
    }
    let cb = queue.commandBuffer().unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
    let baseline = metal.dev.currentAllocatedSize();
    let mut peak_delta = 0usize;

    let mut instances = Vec::with_capacity(INST_HI);
    for frame in 0..FRAMES {
        let n = INST_LO + ((frame as usize * 7) % (INST_HI - INST_LO + 1));
        // Slide dynamic BLAS verts and refit.
        let tx = (frame % 40) as f32 * 0.05;
        verts[0][0] = tx;
        verts[1][0] = tx + 1.0;
        verts[2][0] = tx;
        verts[3][0] = tx + 1.0;
        // SAFETY: shared buffer; CPU write before AS encode.
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                dyn_vbuf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of_val(&verts),
            );
        }
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            let dyn_geom = LiveTriangleGeom {
                vertex: &dyn_vbuf,
                vertex_offset: 0,
                vertex_stride: 12,
                vertex_count: 4,
                vertex_format: MTLAttributeFormat::Float3.0 as u32,
                index: Some((&ibuf, 0)),
                index_stride: 4,
                index_count: 6,
                opaque: true,
            transform: None,
            };
            cache
                .ensure_blas(
                    &queue,
                    blas_vas[0],
                    2 + frame,
                    &[dyn_geom],
                    0x51C0,
                    true,
                    true,
                )
                .expect("BLAS refit");
            for (t, &tlas_va) in tlas_vas.iter().enumerate() {
                instances.clear();
                // Slight per-TLAS phase so counts differ across the five rebuilds.
                let count = (n + t * 3).min(INST_HI).max(INST_LO);
                for i in 0..count {
                    let blas = blas_vas[i % BLAS_COUNT];
                    instances.push(identity_instance(
                        i as u32,
                        blas,
                        (i % 64) as f32 * 0.01,
                    ));
                }
                cache
                    .ensure_tlas(&queue, tlas_va, 100 + frame, &instances)
                    .expect("TLAS rebuild");
            }
            cache.flush_pending_builds();
        }
        if frame % 8 == 7 {
            let cb = queue.commandBuffer().unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            let _ = objc2::rc::autoreleasepool(|_| ());
        }
        if frame >= 16 {
            let now = metal.dev.currentAllocatedSize();
            let delta = now.saturating_sub(baseline);
            peak_delta = peak_delta.max(delta);
            assert!(
                delta < 8 * 1024 * 1024,
                "frame {frame}: currentAllocatedSize grew by {delta} (baseline={baseline}, now={now}); expected flat < 8 MiB"
            );
        }
    }

    let (blas_live, tlas_live, _, _, _) = metal.hw_rt_feed_stats();
    assert_eq!(tlas_live, TLAS_COUNT as u64, "exactly 5 live TLASes");
    assert!(blas_live >= BLAS_COUNT as u64);
    assert!(
        metal.bvh_metal.borrow().refitted() >= FRAMES,
        "expected pooled TLAS/BLAS reuse each frame, refitted={}",
        metal.bvh_metal.borrow().refitted()
    );
    println!(
        "hw_rt 5-TLAS jitter flat: peak_delta={peak_delta} baseline={baseline} frames={FRAMES} tlas_live={tlas_live}"
    );
}

/// VF6 GPU sanitize: NaN/Inf vertices never produce NaN hits; clean triangles keep exact `t`;
/// 100× sanitized build/refit keeps `currentAllocatedSize` flat (256 KiB pooled scratch).
#[test]
fn hw_rt_vf6_gpu_sanitize_nan_safe_and_flat_on_apple9() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        eprintln!("hardware ray tracing requires Apple9 or later");
        return;
    }
    crate::rt_gpu_sanitize::arm_mode_for_test(crate::rt_gpu_sanitize::Mode::Fix);

    let mut verts: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [f32::NAN, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 1.0, 0.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 3, 4, 5];
    let vbuf = upload_bytes(&metal.dev, &verts);
    let ibuf = upload_bytes(&metal.dev, &indices);

    let write_verts = |vbuf: &ProtocolObject<dyn MTLBuffer>, verts: &[[f32; 3]; 6]| {
        // SAFETY: shared buffer; CPU write before AS encode.
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of_val(verts),
            );
        }
    };

    {
        let geom = LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 6,
            vertex_format: MTLAttributeFormat::Float3.0 as u32,
            index: Some((&ibuf, 0)),
            index_stride: 4,
            index_count: 6,
            opaque: true,
            transform: None,
        };
        let mut cache = metal.bvh_metal.borrow_mut();
        cache
            .ensure_blas(&queue, 0x5100, 1, &[geom], 0x5A1, false, true)
            .expect("sanitized BLAS");
        let instances = [identity_instance(11, 0x5100, 0.0)];
        cache
            .ensure_tlas(&queue, 0x5200, 1, &instances)
            .expect("TLAS");
        cache.flush_pending_builds();
    }

    // (a)+(b): clean triangle hits at t=1; NaN triangle never yields a NaN hit distance.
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
kernel void sanitize_probe(instance_acceleration_structure accel [[buffer(0)]],
                           device uint *out [[buffer(1)]],
                           uint id [[thread_position_in_grid]]) {
    // id0 → clean tri at (0.25,0.25); id1 → former NaN tri at (4.25,0.25).
    float xs[2] = {0.25f, 4.25f};
    ray r;
    r.origin = float3(xs[id], 0.25f, 1.0f);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0.0f;
    r.max_distance = 10.0f;
    intersector<triangle_data, instancing> tester;
    auto hit = tester.intersect(r, accel);
    out[id * 2] = hit.type == intersection_type::triangle ? hit.user_instance_id : 0xffffffffu;
    out[id * 2 + 1] = as_type<uint>(hit.distance);
}
"#,
    );
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&shader, None)
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("sanitize_probe"))
        .unwrap();
    let pso = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let out = metal
        .dev
        .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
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
            width: 2,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size, size);
        encoder.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
    }
    // SAFETY: GPU finished; four u32 results.
    let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 4) };
    assert_eq!(words[0], 11, "clean triangle must hit");
    assert_eq!(words[1], 1.0f32.to_bits(), "clean triangle RayT must be exactly 1.0");
    let nan_t = f32::from_bits(words[3]);
    assert!(
        !nan_t.is_nan(),
        "sanitized NaN triangle must not produce a NaN hit distance (got {nan_t})"
    );
    // Collapsed degenerate: miss (or a finite non-hit). Prefer miss.
    assert_eq!(words[2], INVALID, "NaN triangle should miss after sanitize collapse");

    // (c): 100× sanitized BLAS build/refit — allocated size stays flat once TLAS_RING is warm.
    let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
    let mut baseline = metal.dev.currentAllocatedSize();
    for i in 0..100u64 {
        // Nudge the clean triangle slightly so refit has work; keep NaN corner.
        let tx = (i % 10) as f32 * 0.01;
        verts[0][0] = tx;
        verts[1][0] = tx + 1.0;
        verts[2][0] = tx;
        write_verts(&vbuf, &verts);
        let geom = LiveTriangleGeom {
            vertex: &vbuf,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 6,
            vertex_format: MTLAttributeFormat::Float3.0 as u32,
            index: Some((&ibuf, 0)),
            index_stride: 4,
            index_count: 6,
            opaque: true,
            transform: None,
        };
        {
            let mut cache = metal.bvh_metal.borrow_mut();
            cache
                .ensure_blas(&queue, 0x5100, 2 + i, &[geom], 0x5A1, true, true)
                .expect("sanitized refit");
            let instances = [identity_instance(11, 0x5100, 0.0)];
            cache
                .ensure_tlas(&queue, 0x5200, 2 + i, &instances)
                .expect("TLAS update");
            cache.flush_pending_builds();
        }
        if i % 8 == 7 {
            let cb = queue.commandBuffer().unwrap();
            cb.commit();
            cb.waitUntilCompleted();
        }
        if i == TLAS_RING as u64 {
            let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
            baseline = metal.dev.currentAllocatedSize();
        } else if i > TLAS_RING as u64 {
            let now = metal.dev.currentAllocatedSize();
            let delta = now.saturating_sub(baseline);
            assert!(
                delta < 8 * 1024 * 1024,
                "iter {i}: currentAllocatedSize grew by {delta} (baseline={baseline}, now={now})"
            );
        }
    }
    crate::rt_gpu_sanitize::disarm_mode_for_test();
    println!(
        "hw_rt vf6 sanitize: clean hit t=1, nan collapsed miss, 100x flat ok"
    );
}

#[test]
fn hw_rt_static_blas_two_phase_async_compaction_and_alias() {
    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) || !metal.dev.supportsRaytracing() {
        return;
    }
    let queue = metal.hw_rt_build_queue().expect("build queue");
    // Build a 256-triangle static grid so Metal's uncompacted BLAS exceeds 4 KiB and shrinks.
    let mut verts: Vec<[f32; 3]> = Vec::with_capacity(256 * 3);
    for t in 0..256 {
        let x = (t % 16) as f32 * 0.25;
        let y = (t / 16) as f32 * 0.25;
        verts.push([x, y, 0.0]);
        verts.push([x + 0.2, y, 0.0]);
        verts.push([x, y + 0.2, 0.0]);
    }
    let vbuf = upload_bytes(&metal.dev, &verts);
    let geom = LiveTriangleGeom {
        vertex: &vbuf,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: verts.len() as u32,
        vertex_format: MTLAttributeFormat::Float3.0 as u32,
        index: None,
        index_stride: 0,
        index_count: 0,
        opaque: true,
        transform: None,
    };
    let orig_size = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let bvh = cache
            .ensure_blas(&queue, 0xC100, 1, &[geom], 0xC0DE, false, false)
            .expect("static BLAS build");
        let sz = bvh.structure.size();
        cache.copy_guest_as(0xC200, 0xC100);
        cache.flush_pending_builds();
        sz
    };
    // Wait for phase-1 build + size query CB to finish on GPU.
    let fence_cb = queue.commandBuffer().unwrap();
    fence_cb.commit();
    fence_cb.waitUntilCompleted();

    // Phase-2: building a TLAS drains ready compactions and upgrades root + alias.
    let (compacted_count, saved, new_root_size, new_alias_size) = {
        let mut cache = metal.bvh_metal.borrow_mut();
        let instances = [identity_instance(1, 0xC200, 0.0)];
        cache
            .ensure_tlas(&queue, 0xC300, 1, &instances)
            .expect("TLAS after compaction");
        cache.flush_pending_builds();
        let root_sz = cache.bottom.get(&(0xC100, 1)).expect("root").structure.size();
        let alias_sz = cache.bottom.get(&(0xC200, 1)).expect("alias").structure.size();
        (cache.compacted(), cache.compacted_saved_bytes(), root_sz, alias_sz)
    };
    let fence_cb2 = queue.commandBuffer().unwrap();
    fence_cb2.commit();
    fence_cb2.waitUntilCompleted();

    assert!(
        compacted_count >= 1 && saved > 0,
        "expected static BLAS compaction: orig_size={orig_size} compacted={compacted_count} saved={saved}"
    );
    assert_eq!(new_root_size, new_alias_size, "alias must share compacted BLAS");
    assert!(
        new_root_size < orig_size,
        "compacted size {new_root_size} must be < orig {orig_size}"
    );
}

#[test]
fn hw_rt_released_pool_ranges_drop_unreferenced_blas_only() {
    let mut cache = BvhMetalCache::default();
    cache.bottom_generation.insert(0x1000, 1);
    cache.bottom_generation.insert(0x2000, 2);
    cache.bottom_generation.insert(0x5000, 3);
    // Live TLAS outside the released pool still references 0x2000.
    cache.tlas_blas_refs.insert(0x9000, vec![0x2000]);

    let before = cache.order_errors();
    cache.invalidate_guest_as_in_ranges(&[(0x1000, 0x3000)]);
    assert_eq!(
        cache.order_errors(),
        before,
        "pool release must not bump order-error counters"
    );

    assert!(
        !cache.has_blas(0x1000),
        "BLAS in released pool must drop"
    );
    assert!(
        cache.has_blas(0x2000),
        "BLAS still referenced by a live TLAS must survive"
    );
    assert!(
        cache.has_blas(0x5000),
        "BLAS outside released ranges must survive"
    );
    assert_eq!(cache.bottom_generation.len(), 2);
}

#[test]
fn hw_rt_released_pool_ranges_drop_tlas_then_unprotect_blas() {
    let mut cache = BvhMetalCache::default();
    cache.bottom_generation.insert(0x1000, 1);
    cache.top_generation.insert(0x1100, 9);
    cache.tlas_blas_refs.insert(0x1100, vec![0x1000]);

    cache.invalidate_guest_as_in_ranges(&[(0x1000, 0x2000)]);

    assert!(
        !cache.top_generation.contains_key(&0x1100),
        "TLAS in released pool must drop"
    );
    assert!(
        !cache.has_blas(0x1000),
        "BLAS only protected by that TLAS must drop after it"
    );
    assert!(cache.tlas_blas_refs.is_empty());
}

#[test]
fn hw_rt_released_pool_empty_or_miss_ranges_fail_closed() {
    let mut cache = BvhMetalCache::default();
    cache.bottom_generation.insert(0x1000, 1);
    cache.invalidate_guest_as_in_ranges(&[]);
    cache.invalidate_guest_as_in_ranges(&[(0x8000, 0x9000)]);
    assert!(
        cache.has_blas(0x1000),
        "unrelated/empty ranges must leave AS in place"
    );
}

#[test]
fn hw_rt_released_pool_feed_stats_drop_with_live_blas_on_apple9() {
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
    let mut cache = BvhMetalCache::default();
    cache.publish_fresh_blas_with_cap(0x1000, 1, 1, Vec::new(), make_bvh(), 64);
    cache.publish_fresh_blas_with_cap(0x2000, 2, 2, Vec::new(), make_bvh(), 64);
    cache.tlas_blas_refs.insert(0x9000, vec![0x2000]);
    let (blas_before, ..) = cache.feed_stats();
    assert_eq!(blas_before, 2);

    cache.invalidate_guest_as_in_ranges(&[(0x1000, 0x1800)]);
    let (blas_live, ..) = cache.feed_stats();
    assert_eq!(blas_live, 1, "feed_stats blas_live must drop for released-pool BLAS");
    assert!(cache.has_blas(0x2000));
    assert!(!cache.has_blas(0x1000));
}
