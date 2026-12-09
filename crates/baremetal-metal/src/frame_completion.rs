//! Frame slot lifetime follows actual Metal completion, including for presentation commands.

use baremetal_core::frame_overlap::{self, Completion, Mode};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandBuffer;
use std::ptr::NonNull;
use std::sync::Mutex;

pub(crate) fn track(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    if frame_overlap::mode() == Mode::Off {
        return;
    }
    let Some(completion) = Completion::for_commit() else {
        return;
    };
    let completion = Mutex::new(Some(completion));
    let callback = block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        objc2::rc::autoreleasepool(|_| {
            if let Some(completion) = completion.lock().unwrap_or_else(|e| e.into_inner()).take() {
                completion.completed();
            }
        });
    });
    // SAFETY: Metal copies the block and invokes it after the command buffer stops using resources.
    unsafe { cb.addCompletedHandler(&*callback as *const _ as *mut _) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::Metal;
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLSharedEvent};

    #[test]
    fn frame_overlap_waits_for_both_metal_queues_before_reusing_the_slot() {
        // The gate runs this test in audit mode, which refuses a third live generation.
        if frame_overlap::mode() != Mode::Check {
            return;
        }
        let Ok(metal) = Metal::new() else {
            crate::msc::skip_or_fail("the frame overlap test requires Metal");
            return;
        };
        let graphics = metal.dev.newCommandQueue().unwrap();
        let compute = metal.dev.newCommandQueue().unwrap();
        let a = graphics.commandBuffer().unwrap();
        let b = compute.commandBuffer().unwrap();
        let release_a = metal.dev.newSharedEvent().unwrap();
        let release_b = metal.dev.newSharedEvent().unwrap();

        assert_eq!(frame_overlap::admit(4001).lead, Some(0));
        let lease = frame_overlap::present_lease(4001).unwrap();
        let old = lease.with_present_keys([3], |keys| keys.as_ptr() as usize);
        a.encodeWaitForEvent_value(ProtocolObject::from_ref(&*release_a), 1);
        b.encodeWaitForEvent_value(ProtocolObject::from_ref(&*release_b), 1);
        frame_overlap::encode(vec![lease.clone()], || {
            track(&a);
            a.commit();
            track(&b);
            b.commit();
        });
        lease.seal();
        drop(lease);
        assert_eq!(frame_overlap::admit(4002).lead, Some(1));
        frame_overlap::present_lease(4002).unwrap().seal();

        let both_pending = frame_overlap::admit(4003).full;
        // Keep the compute queue waiting after the graphics queue reports completion.
        release_a.setSignaledValue(1);
        a.waitUntilCompleted();
        let compute_pending = frame_overlap::admit(4003).full;
        release_b.setSignaledValue(1);
        b.waitUntilCompleted();
        assert!(both_pending);
        assert!(compute_pending);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            if frame_overlap::admit(4003).lead.is_some() {
                break;
            }
            assert!(
                std::time::Instant::now() < until,
                "both completion callbacks must retire the slot"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let new = frame_overlap::present_lease(4003).unwrap();
        new.with_present_keys([9], |keys| assert_eq!(keys.as_ptr() as usize, old));
        new.seal();
        println!("frame overlap: two Metal queues completed before slot reuse");
    }
}
