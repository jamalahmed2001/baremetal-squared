use super::*;

#[test]
fn off_unless_explicitly_enabled() {
    let switch = baremetal_core::switches::METALFX_FRAME_INTERPOLATION;
    assert!(!switch.on_for(None));
    assert!(!switch.on_for(Some("0".as_ref())));
    assert!(switch.on_for(Some("1".as_ref())));
}

#[test]
fn plans_midpoint_only_at_25_base_fps_or_faster() {
    let t = Instant::now();
    let ms = |n| Duration::from_millis(n);
    let mut c = Cadence {
        previous_real_ready: t,
        real_ready: t + ms(40),
        previous_real_present: t + ms(24),
        real_deadline: t + ms(64),
        work_budget: ms(4),
    };
    let p = c.plan(c.real_ready).unwrap();
    assert_eq!(p.midpoint, t + ms(44));
    assert_eq!(p.real_deadline, c.real_deadline);
    assert_eq!(p.delta, ms(40));
    assert!(c.plan(c.real_ready + ms(1)).is_none());
    c.real_ready += Duration::from_nanos(1);
    assert!(c.plan(c.real_ready).is_none());
    c.real_ready = t + ms(39);
    assert!(c.plan(c.real_ready).is_none()); // 25 ms real-frame hold
    c.real_ready = t;
    assert!(c.plan(c.real_ready).is_none()); // no independent real frame
}

#[test]
fn encodes_synthetic_color_depth_and_motion() {
    use objc2_metal::{
        MTLClearColor, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLLoadAction,
        MTLRenderPassDescriptor, MTLStoreAction, MTLTextureDescriptor,
    };

    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let color_format = MTLPixelFormat::RGBA16Float;
    let depth_format = MTLPixelFormat::Depth32Float;
    let motion_format = MTLPixelFormat::RG16Float;
    let desc = InterpolationDesc {
        size: [128, 128],
        color: color_format,
        depth: depth_format,
        motion: motion_format,
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let Some(mut fx) = FrameInterpolator::create(&queue, desc).expect("interpolator") else {
        eprintln!("MetalFX frame interpolation unavailable on this OS or GPU");
        return;
    };
    let cb = queue.commandBuffer().unwrap();
    let texture = |format, usage| {
        // SAFETY: This is a valid size for a 2D texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, 128, 128, false,
            )
        };
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(usage);
        metal.dev.newTextureWithDescriptor(&d).unwrap()
    };
    let [color, depth, motion, output] = fx.usage();
    let target = MTLTextureUsage::RenderTarget;
    let previous = texture(color_format, color | target);
    let current = texture(color_format, color | target);
    let depth = texture(depth_format, depth | target);
    let motion = texture(motion_format, motion | target);
    let output = texture(color_format, output);
    for (tex, value) in [(&previous, 0.25), (&current, 0.5), (&motion, 0.0)] {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: 0 is a valid colour attachment index.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(tex));
        a.setClearColor(MTLClearColor {
            red: value,
            green: value,
            blue: value,
            alpha: 1.0,
        });
        a.setLoadAction(MTLLoadAction::Clear);
        a.setStoreAction(MTLStoreAction::Store);
        cb.renderCommandEncoderWithDescriptor(&pass)
            .unwrap()
            .endEncoding();
    }
    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    let a = pass.depthAttachment();
    a.setTexture(Some(&depth));
    a.setClearDepth(0.5);
    a.setLoadAction(MTLLoadAction::Clear);
    a.setStoreAction(MTLStoreAction::Store);
    cb.renderCommandEncoderWithDescriptor(&pass)
        .unwrap()
        .endEncoding();
    let frame = InterpolationFrame {
        previous: &previous,
        current: &current,
        depth: &depth,
        motion: &motion,
        output: &output,
        motion_scale: [1.0, 1.0],
        near: 0.1,
        far: 100.0,
        vertical_fov_degrees: 70.0,
        depth_reversed: false,
        reset_history: true,
    };
    let now = Instant::now();
    let cadence = Cadence {
        previous_real_ready: now - Duration::from_millis(32),
        real_ready: now,
        previous_real_present: now - Duration::from_millis(4),
        real_deadline: now + Duration::from_millis(24),
        work_budget: Duration::from_millis(1),
    };
    // SAFETY: All encoders are closed, texture accesses are ordered and output has its own allocation.
    assert!(
        unsafe { fx.encode(&cb, &frame, &cadence) }
            .unwrap()
            .is_some()
    );
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
}
