use super::*;
use pace::{Decision, Sample};

#[test]
fn mode_off_unless_interp_or_alias() {
    assert_eq!(
        match baremetal_core::switches::INTERP.on_for(None) {
            false => Mode::Off,
            true => Mode::MetalFx,
        },
        Mode::Off
    );
    assert!(baremetal_core::switches::INTERP.on_for(Some("1".as_ref())));
    assert!(baremetal_core::switches::INTERP.on_for(Some("blend".as_ref())));
    assert!(!baremetal_core::switches::METALFX_FRAME_INTERPOLATION.on_for(None));
    assert!(baremetal_core::switches::METALFX_FRAME_INTERPOLATION.on_for(Some("1".as_ref())));
}

#[test]
fn plan_spaces_mid_and_real_by_half_interval() {
    let t = Instant::now();
    let ms = Duration::from_millis;
    let sample = Sample {
        previous_real_present: t,
        real_ready: t + ms(40),
        interval: ms(40),
    };
    assert_eq!(
        pace::plan(sample),
        Decision::Pair {
            mid: t + ms(20),
            real: t + ms(40),
        }
    );
}

#[test]
fn plan_skips_mid_when_real_late_by_more_than_one_interval() {
    let t = Instant::now();
    let ms = Duration::from_millis;
    // Expected real at t+40; late by >40 ms → ready after t+80.
    let late = Sample {
        previous_real_present: t,
        real_ready: t + ms(81),
        interval: ms(40),
    };
    assert!(pace::real_late_by_more_than_one_interval(late));
    assert_eq!(pace::plan(late), Decision::RealOnly);

    let on_time = Sample {
        previous_real_present: t,
        real_ready: t + ms(50),
        interval: ms(40),
    };
    assert!(!pace::real_late_by_more_than_one_interval(on_time));
    assert!(matches!(pace::plan(on_time), Decision::Pair { .. }));
}

#[test]
fn plan_skips_zero_interval() {
    let t = Instant::now();
    assert_eq!(
        pace::plan(Sample {
            previous_real_present: t,
            real_ready: t,
            interval: Duration::ZERO,
        }),
        Decision::RealOnly
    );
}

#[test]
fn sleep_until_caps_and_clamps() {
    let t = Instant::now();
    let ms = Duration::from_millis;
    assert_eq!(pace::sleep_until(t, t + ms(50), ms(10)), ms(10));
    assert_eq!(pace::sleep_until(t + ms(5), t, ms(10)), Duration::ZERO);
}

#[test]
fn encodes_synthetic_color_depth_motion_non_black() {
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBuffer, MTLClearColor, MTLCommandEncoder, MTLCommandQueue,
        MTLDevice, MTLLoadAction, MTLOrigin, MTLRenderPassDescriptor, MTLResourceOptions, MTLSize,
        MTLStorageMode, MTLStoreAction, MTLTextureDescriptor, MTLTextureUsage,
    };

    let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
        return;
    };
    let color_format = MTLPixelFormat::RGBA16Float;
    let depth_format = MTLPixelFormat::Depth32Float;
    let motion_format = MTLPixelFormat::RG16Float;
    let desc = InterpolationDesc {
        size: [64, 64],
        color: color_format,
        depth: depth_format,
        motion: motion_format,
    };
    let queue = metal.dev.newCommandQueue().unwrap();
    let Some(mut fx) = FrameInterpolator::create(&queue, desc).expect("interpolator") else {
        eprintln!("MetalFX frame interpolation unavailable on this OS or GPU");
        return;
    };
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
    let [color_u, depth_u, motion_u, output_u] = fx.usage();
    let target = MTLTextureUsage::RenderTarget;
    let previous = texture(color_format, color_u | target);
    let current = texture(color_format, color_u | target);
    let depth = texture(depth_format, depth_u | target);
    let motion = texture(motion_format, motion_u | target);
    let output = texture(color_format, output_u);
    let cb = queue.commandBuffer().unwrap();
    for (tex, value) in [(&previous, 0.25), (&current, 0.75), (&motion, 0.0)] {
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
        depth_reversed: true,
        jitter: [0.0, 0.0],
        reset_history: true,
        delta_secs: 0.032,
    };
    // SAFETY: encoders closed; output is a distinct private allocation.
    unsafe { fx.encode(&cb, &frame) }.expect("encode");
    // Read centre texel back through a shared buffer (RGBA16F → 8 bytes).
    let read = metal
        .dev
        .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
        .expect("readback");
    let blit = cb.blitCommandEncoder().expect("blit");
    // SAFETY: 1x1 centre copy into 8-byte buffer.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &output,
            0,
            0,
            MTLOrigin {
                x: 32,
                y: 32,
                z: 0,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            &read,
            0,
            8,
            8,
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
    assert_eq!([output.width(), output.height()], [64, 64]);
    let bytes = unsafe { std::slice::from_raw_parts(read.contents().as_ptr() as *const u16, 4) };
    let non_black = bytes[..3].iter().any(|&h| h != 0 && h != 0x8000);
    assert!(
        non_black,
        "interpolator output centre was black/zero: {bytes:?}"
    );
}
