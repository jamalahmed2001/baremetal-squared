//! `VICTORY_INDIRECT_COMMANDS=1`: coalesce direct compute runs into one `executeCommandsInBuffer`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;
type Icb = Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>;

/// Whether `VICTORY_INDIRECT_COMMANDS=1` (default off).
pub fn env_enabled() -> bool {
    std::env::var("VICTORY_INDIRECT_COMMANDS").is_ok_and(|v| v.trim() == "1")
}

/// Descriptor for a compute ICB that inherits pipeline and kernel buffers from the parent encoder.
pub fn make_compute_icb(dev: &Dev, max_commands: usize) -> Result<Icb, String> {
    let d = MTLIndirectCommandBufferDescriptor::new();
    d.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
    d.setInheritPipelineState(true);
    d.setInheritBuffers(true);
    d.setMaxKernelBufferBindCount(31);
    // SAFETY: descriptor is configured for ConcurrentDispatch only; max_commands > 0.
    unsafe {
        dev.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
            &d,
            max_commands,
            MTLResourceOptions::StorageModePrivate,
        )
    }
    .ok_or_else(|| "newIndirectCommandBuffer failed".into())
}

/// CPU-encode `groups` / `tpg` into slots `0..groups.len()` of `icb`.
pub fn encode_direct_dispatches(
    icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
    groups: &[[usize; 3]],
    tpg: [usize; 3],
) {
    let tpg = MTLSize {
        width: tpg[0],
        height: tpg[1],
        depth: tpg[2],
    };
    for (i, g) in groups.iter().enumerate() {
        // SAFETY: index is below the ICB's maxCommandCount (caller sized it).
        let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
        cmd.reset();
        cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: g[0],
                height: g[1],
                depth: g[2],
            },
            tpg,
        );
    }
}

/// One `executeCommandsInBuffer` over `0..n` on a compute encoder that already holds the pipeline
/// and bindings.
pub fn execute(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
    n: usize,
) {
    encoder.useResource_usage(
        ProtocolObject::from_ref(icb),
        MTLResourceUsage::Read,
    );
    // SAFETY: range lies inside the ICB (`n` ≤ maxCommandCount).
    unsafe {
        encoder.executeCommandsInBuffer_withRange(
            icb,
            NSRange {
                location: 0,
                length: n,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_create_empty_icb_on_metal() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let icb = make_compute_icb(&dev, 8).expect("icb");
        assert_eq!(icb.size(), 8);
    }
}
