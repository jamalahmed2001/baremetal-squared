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

/// Compute ICB: inherit pipeline; each slot binds its own buffers (`inheritBuffers = false`).
pub fn make_compute_icb(dev: &Dev, max_commands: usize) -> Result<Icb, String> {
    let d = MTLIndirectCommandBufferDescriptor::new();
    d.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
    d.setInheritPipelineState(true);
    // Different root bytes per dispatch (bulk hash×N) still coalesce when each slot binds itself.
    d.setInheritBuffers(false);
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

/// One slot's CPU-known group count plus the kernel buffers it binds (heap + argument buffer).
pub struct DirectBind<'a> {
    pub groups: [usize; 3],
    /// `(buffer, offset, slot)` — typically heaps at 0/1 and the root argument buffer at 2.
    pub buffers: &'a [(&'a ProtocolObject<dyn MTLBuffer>, usize, usize)],
}

/// CPU-encode `binds` into slots `0..binds.len()` of `icb` with `tpg`.
pub fn encode_direct_dispatches_bound(
    icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
    binds: &[DirectBind<'_>],
    tpg: [usize; 3],
) {
    let tpg = MTLSize {
        width: tpg[0],
        height: tpg[1],
        depth: tpg[2],
    };
    for (i, b) in binds.iter().enumerate() {
        // SAFETY: index is below the ICB's maxCommandCount (caller sized it).
        let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
        cmd.reset();
        for &(buf, offset, slot) in b.buffers {
            // SAFETY: slot < maxKernelBufferBindCount; buffer lives for the execute.
            unsafe { cmd.setKernelBuffer_offset_atIndex(buf, offset, slot) };
        }
        cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: b.groups[0],
                height: b.groups[1],
                depth: b.groups[2],
            },
            tpg,
        );
    }
}

/// CPU-encode `groups` / `tpg` into slots `0..groups.len()`, binding `kernel` at `slot` on each
/// (offline `--icb-cost` and tests that share one buffer across the run).
pub fn encode_direct_dispatches(
    icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
    groups: &[[usize; 3]],
    tpg: [usize; 3],
    kernel: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
) {
    let tpg_sz = MTLSize {
        width: tpg[0],
        height: tpg[1],
        depth: tpg[2],
    };
    for (i, g) in groups.iter().enumerate() {
        // SAFETY: index is below the ICB's maxCommandCount (caller sized it).
        let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
        cmd.reset();
        if let Some((buf, slot)) = kernel {
            // SAFETY: slot in range; buffer lives for the execute.
            unsafe { cmd.setKernelBuffer_offset_atIndex(buf, 0, slot) };
        }
        cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: g[0],
                height: g[1],
                depth: g[2],
            },
            tpg_sz,
        );
    }
}

/// One `executeCommandsInBuffer` over `0..n` on a compute encoder that already holds the pipeline.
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
