use super::*;

#[test]
fn off_unless_explicitly_enabled() {
    let switch = baremetal_core::switches::METALFX_FRAME_INTERPOLATION;
    assert!(!switch.on_for(None));
    assert!(!switch.on_for(Some("0".as_ref())));
    assert!(switch.on_for(Some("1".as_ref())));
}

#[test]
fn wired_present_path_passthrough_when_off_or_incomplete() {
    assert!(!enabled());
    let mut ctrl = PresentInterpolation::default();
    assert_eq!(ctrl.decide(Instant::now()), MidpointDecision::PassThrough);
    // Public note_inputs is a no-op while the switch is off: history stays empty.
    ctrl.note_real_presented(Instant::now());
    assert_eq!(ctrl.decide(Instant::now()), MidpointDecision::PassThrough);
    assert_eq!(ctrl.encoded(), 0);
}

#[test]
fn drawable_budget_gate_allows_at_most_one_inflight() {
    // Reset any leftover count from other tests in this process.
    while inflight_drawables() > 0 {
        end_drawable();
    }
    assert!(drawable_budget_allows_interpolation());
    begin_drawable();
    assert_eq!(inflight_drawables(), 1);
    assert!(drawable_budget_allows_interpolation());
    begin_drawable();
    assert_eq!(inflight_drawables(), 2);
    assert!(!drawable_budget_allows_interpolation());
    let ctrl = PresentInterpolation::default();
    // >= 2 in flight: skip interpolation cleanly rather than stalling on nextDrawable.
    assert_eq!(ctrl.decide_unchecked(Instant::now()), MidpointDecision::PassThrough);
    end_drawable();
    assert!(drawable_budget_allows_interpolation());
    end_drawable();
    assert_eq!(inflight_drawables(), 0);
    assert!(drawable_budget_allows_interpolation());
}

#[test]
fn wired_present_path_encodes_midpoint_when_history_and_cadence_allow() {
    use objc2::runtime::ProtocolObject;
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
    let queue = metal.dev.newCommandQueue().unwrap();
    let desc = InterpolationDesc {
        size: [64, 64],
        color: color_format,
        depth: depth_format,
        motion: motion_format,
    };
    let Some(probe) = FrameInterpolator::create(&queue, desc.clone()).expect("interpolator") else {
        eprintln!("MetalFX frame interpolation unavailable on this OS or GPU");
        return;
    };
    let [color_u, depth_u, motion_u, output_u] = probe.usage();
    drop(probe);
    let texture = |format, usage| {
        // SAFETY: valid 2D size.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, 64, 64, false,
            )
        };
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(usage);
        metal.dev.newTextureWithDescriptor(&d).unwrap()
    };
    let target = MTLTextureUsage::RenderTarget;
    let clear = |cb: &ProtocolObject<dyn MTLCommandBuffer>, tex: &RawTexture, value: f64| {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: colour attachment 0 exists.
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
    };

    let mut ctrl = PresentInterpolation::default();
    let ms = |n| Duration::from_millis(n);
    let prev_color = texture(color_format, color_u | target);
    let prev_depth = texture(depth_format, depth_u | target);
    let prev_motion = texture(motion_format, motion_u | target);
    let cur_color = texture(color_format, color_u | target);
    let cur_depth = texture(depth_format, depth_u | target);
    let cur_motion = texture(motion_format, motion_u | target);
    let _ = output_u;

    let warm = queue.commandBuffer().unwrap();
    clear(&warm, &prev_color, 0.25);
    clear(&warm, &cur_color, 0.5);
    clear(&warm, &prev_motion, 0.0);
    clear(&warm, &cur_motion, 0.0);
    for depth in [&prev_depth, &cur_depth] {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        let a = pass.depthAttachment();
        a.setTexture(Some(depth));
        a.setClearDepth(0.5);
        a.setLoadAction(MTLLoadAction::Clear);
        a.setStoreAction(MTLStoreAction::Store);
        warm.renderCommandEncoderWithDescriptor(&pass)
            .unwrap()
            .endEncoding();
    }
    warm.commit();
    warm.waitUntilCompleted();

    // Wall-clock cadence: encode uses Instant::now(), so real_ready must be "now".
    let ready = Instant::now();
    let previous_ready = ready - ms(40);
    ctrl.note_inputs_unchecked(
        &prev_color,
        &prev_depth,
        &prev_motion,
        true,
        previous_ready,
    );
    ctrl.previous_real_present = Some(ready - ms(16));
    ctrl.note_inputs_unchecked(&cur_color, &cur_depth, &cur_motion, false, ready);
    ctrl.work_budget = ms(1);

    assert!(matches!(
        ctrl.decide_unchecked(ready),
        MidpointDecision::Encode(_)
    ));
    let cb = queue.commandBuffer().unwrap();
    // SAFETY: warm-up finished; no encoder open on `cb`.
    let encoded = unsafe { ctrl.encode_midpoint(&queue, &cb, ready) }
        .expect("encode")
        .expect("midpoint plan");
    assert!(encoded.1.width() == 64);
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
    assert_eq!(ctrl.encoded(), 1);
    assert_eq!(
        ctrl.decide_unchecked(ready),
        MidpointDecision::PassThrough
    );
}

#[test]
fn plans_midpoint_from_10_base_fps_through_60_fps() {
    let t = Instant::now();
    let ms = |n| Duration::from_millis(n);
    // previous_present ≈ previous_ready + small hold (decide wires deadline = present + delta).
    let plan_ok = |delta_ms: u64, hold_ms: u64| {
        let c = Cadence {
            previous_real_ready: t,
            real_ready: t + ms(delta_ms),
            previous_real_present: t + ms(hold_ms),
            real_deadline: t + ms(hold_ms) + ms(delta_ms),
            work_budget: ms(1),
        };
        let p = c.plan(c.real_ready).unwrap_or_else(|| {
            panic!("expected midpoint plan at {delta_ms} ms (hold {hold_ms} ms)")
        });
        let interval = c.real_deadline - c.previous_real_present;
        assert_eq!(p.midpoint, c.previous_real_present + interval / 2);
        assert_eq!(p.real_deadline, c.real_deadline);
        assert_eq!(p.delta, ms(delta_ms));
    };
    // Heavy GTA VI scenes (prison / diner) sit in the former dead zone of 12–18 real fps.
    // hold must satisfy hold + delta/2 >= delta + work_budget so the midpoint is still reachable.
    plan_ok(83, 48); // 12 fps
    plan_ok(66, 40); // 15 fps
    plan_ok(55, 32); // 18 fps
    plan_ok(45, 27); // ~22 fps (previous 20 fps floor)
    plan_ok(33, 20); // 30 fps
    plan_ok(16, 10); // ~60 fps upper engagement

    // Stall / loading frame: <10 fps (>100 ms interval) must refuse the synthetic frame.
    for delta_ms in [101_u64, 120, 250] {
        let c = Cadence {
            previous_real_ready: t,
            real_ready: t + ms(delta_ms),
            previous_real_present: t + ms(8),
            real_deadline: t + ms(8) + ms(delta_ms),
            work_budget: ms(1),
        };
        assert!(
            c.plan(c.real_ready).is_none(),
            "{delta_ms} ms base interval must refuse interpolation"
        );
    }

    let mut c = Cadence {
        previous_real_ready: t,
        real_ready: t + ms(40),
        previous_real_present: t + ms(24),
        real_deadline: t + ms(64),
        work_budget: ms(4),
    };
    let p = c.plan(c.real_ready).unwrap();
    assert_eq!(p.midpoint, t + ms(44));
    assert_eq!(p.delta, ms(40));
    assert!(c.plan(c.real_ready + ms(1)).is_none());
    c.real_ready += Duration::from_nanos(1);
    assert!(c.plan(c.real_ready).is_none());
    // hold = deadline - ready; 56 ms exceeds MAX_REAL_HOLD (55).
    c.previous_real_present = t + ms(24);
    c.real_deadline = t + ms(64);
    c.real_ready = t + ms(8); // hold = 56 ms
    assert!(c.plan(c.real_ready).is_none());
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
