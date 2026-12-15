//! The worker's order of service (pure), the spare textures, and a deferred present on a layer
//! with no window.

use super::*;
use crate::metal::Metal;
use objc2_foundation::{NSSize, NSString};
use objc2_quartz_core::CAMetalLayer;

fn inbox(requests: Vec<Request<&'static str>>) -> Inbox<&'static str> {
    let mut i = Inbox::default();
    for r in requests {
        i.push(r);
    }
    i
}

#[test]
fn acquire_requests_are_served_in_order() {
    let mut i = inbox(vec![Request::Acquire(false), Request::Acquire(false)]);
    assert_eq!(i.wanted(), Some(false));
    assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    assert!(i.is_empty());
    assert_eq!(i.wanted(), None);
    assert_eq!(i.deliver(false), None, "nothing wants a drawable");
}

/// The case of a window: the worker waits for the drawable of a present's request when a job
/// comes; that drawable goes to the job, and the request is served by the next one.
#[test]
fn a_job_takes_the_drawable_its_request_was_waiting_for() {
    let mut i = inbox(vec![Request::Acquire(false)]);
    assert_eq!(i.wanted(), Some(false));
    // The job arrives while the worker waits in nextDrawable.
    i.push(Request::Present(false, "real"));
    i.push(Request::Acquire(false));
    assert_eq!(i.deliver(false), Some(Delivery::Job("real")));
    assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    assert!(i.is_empty());
}

#[test]
fn a_job_is_acquired_for_first_in_its_own_mode() {
    let mut i = inbox(vec![Request::Acquire(false), Request::Present(true, "hdr")]);
    assert_eq!(i.wanted(), Some(true), "the job's mode first");
    // A drawable of the other mode goes to the request, not to the job.
    assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    assert_eq!(i.deliver(true), Some(Delivery::Job("hdr")));
    assert!(i.is_empty());
}

fn gpu() -> Option<Metal> {
    crate::msc::test_resource(Metal::new())
}

#[test]
fn spares_are_capped_reused_and_dropped_on_a_new_size() {
    let Some(m) = gpu() else { return };
    let f = MTLPixelFormat::BGRA8Unorm;
    let mut s = Spares::default();
    let taken: Vec<Tex> = (0..SPARES).map(|_| s.take(&m.dev, [8, 4], f).unwrap()).collect();
    assert!(s.take(&m.dev, [8, 4], f).is_none(), "all out in jobs");
    let back = s.back();
    let ptrs: Vec<_> = taken.iter().map(Retained::as_ptr).collect();
    // One stays out in a job; the others come back.
    let mut taken = taken;
    let out = taken.pop().unwrap();
    for t in taken {
        back.send(t).unwrap();
    }
    let again = s.take(&m.dev, [8, 4], f).unwrap();
    assert!(ptrs.contains(&Retained::as_ptr(&again)), "a returned one is reused");
    assert_eq!(s.made, SPARES);
    back.send(again).unwrap();
    // The returned ones of the old size are dropped; one of the new size is made.
    let t = s.take(&m.dev, [16, 8], f).unwrap();
    assert_eq!((t.width(), t.height()), (16, 8));
    assert_eq!(s.made, 2, "the one out in a job and the new one");
    drop(out);
}

const COPY: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out v(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o; o.position = float4(p * 2.0 - 1.0, 0.0, 1.0); o.uv = float2(p.x, 1.0 - p.y); return o;
}
fragment float4 f(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return t.sample(s, in.uv);
}
"#;

/// A job puts its picture on the drawable it is given, presents it, and sends the picture back.
#[test]
fn a_deferred_job_draws_its_picture_on_the_drawable_and_gives_it_back() {
    let Some(m) = gpu() else { return };
    let (w, h) = (8, 4);
    let layer = CAMetalLayer::new();
    layer.setDevice(Some(&m.dev));
    layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    layer.setFramebufferOnly(false);
    layer.setDrawableSize(NSSize {
        width: w as f64,
        height: h as f64,
    });
    let lib = m
        .dev
        .newLibraryWithSource_options_error(&NSString::from_str(COPY), None)
        .unwrap();
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
    d.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
    // SAFETY: colour attachment 0 always exists.
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }
        .setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    let pipeline = m.dev.newRenderPipelineStateWithDescriptor_error(&d).unwrap();
    let mut spares = Spares::default();
    let picture = spares
        .take(&m.dev, [w, h], MTLPixelFormat::BGRA8Unorm)
        .unwrap();
    let px = [10u8, 20, 30, 255].repeat(w * h);
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    let ptr = std::ptr::NonNull::new(px.as_ptr().cast_mut().cast()).unwrap();
    // SAFETY: `px` holds `h` rows of `w * 4` bytes; the texture is shared.
    unsafe { picture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, ptr, w * 4) };
    let queue = m.dev.newCommandQueue().unwrap();
    let job = Deferred {
        queue: queue.clone(),
        pipeline,
        picture,
        at: 0.0,
        back: spares.back(),
    };
    let drawable = layer.nextDrawable().unwrap();
    job.present(Some(&drawable));
    let cb = queue.commandBuffer().unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    let mut out = vec![0u8; w * h * 4];
    let optr = std::ptr::NonNull::new(out.as_mut_ptr().cast()).unwrap();
    // SAFETY: `out` holds the drawable's rows; the layer is not frame-buffer only.
    unsafe {
        drawable
            .texture()
            .getBytes_bytesPerRow_fromRegion_mipmapLevel(optr, w * 4, region, 0)
    };
    assert_eq!(out, px, "the drawable holds the picture");
    let back = spares.take(&m.dev, [w, h], MTLPixelFormat::BGRA8Unorm).unwrap();
    assert_eq!(spares.made, 1, "the picture came back and was reused");
    drop(back);
}

/// Without a drawable the job still gives its picture back.
#[test]
fn a_job_without_a_drawable_gives_its_picture_back() {
    let Some(m) = gpu() else { return };
    let mut spares = Spares::default();
    let picture = spares.take(&m.dev, [4, 4], MTLPixelFormat::BGRA8Unorm).unwrap();
    let lib = m
        .dev
        .newLibraryWithSource_options_error(&NSString::from_str(COPY), None)
        .unwrap();
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
    d.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
    // SAFETY: colour attachment 0 always exists.
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }
        .setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    let job = Deferred {
        queue: m.dev.newCommandQueue().unwrap(),
        pipeline: m.dev.newRenderPipelineStateWithDescriptor_error(&d).unwrap(),
        picture,
        at: 0.0,
        back: spares.back(),
    };
    job.present(None);
    for _ in 0..SPARES {
        assert!(spares.take(&m.dev, [4, 4], MTLPixelFormat::BGRA8Unorm).is_some());
    }
    assert_eq!(spares.made, SPARES, "the one given back was reused");
}
