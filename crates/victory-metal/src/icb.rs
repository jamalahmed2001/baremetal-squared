//! Coalesce direct compute runs into one ICB execute (`VICTORY_INDIRECT_COMMANDS=0` off; default on).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;
type Icb = Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>;

/// `VICTORY_INDIRECT_COMMANDS=0` off; unset / any other value → on.
pub fn env_enabled() -> bool {
    parse_env(std::env::var("VICTORY_INDIRECT_COMMANDS").ok().as_deref())
}

fn parse_env(v: Option<&str>) -> bool {
    v != Some("0")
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

/// One `executeCommandsInBuffer` over `0..n` on a compute encoder that already holds the pipeline.
pub fn execute(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
    n: usize,
) {
    encoder.useResource_usage(ProtocolObject::from_ref(icb), MTLResourceUsage::Read);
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

/// `(runs with L≥2, cmds in those runs)` for a stream where `compat(head, j)` joins `j` to `head`.
pub fn count_runs(n: usize, mut compat: impl FnMut(usize, usize) -> bool) -> (u64, u64) {
    let mut runs = 0u64;
    let mut cmds = 0u64;
    let mut i = 0;
    while i < n {
        let mut end = i + 1;
        while end < n && compat(i, end) {
            end += 1;
        }
        let len = (end - i) as u64;
        if len >= 2 {
            runs += 1;
            cmds += len;
        }
        i = end;
    }
    (runs, cmds)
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

    #[test]
    fn equal_roots_gate_forms_no_runs_when_roots_differ() {
        // Bulk world shape: same pipe+tpg, different root each cmd (run 349 / fat-cb).
        let roots = [1u8, 2, 1, 2, 1, 2, 1, 2];
        let same_pipe_tpg = |_i, _j| true;
        let equal_roots = |i, j| same_pipe_tpg(i, j) && roots[i] == roots[j];
        let (runs, cmds) = count_runs(roots.len(), equal_roots);
        assert_eq!((runs, cmds), (0, 0), "old gate: every L=1");
        let (runs, cmds) = count_runs(roots.len(), same_pipe_tpg);
        assert_eq!((runs, cmds), (1, 8), "per-command binds: one run of 8");
    }

    #[test]
    fn pipeline_change_breaks_a_run() {
        let pipe = [0u8, 0, 0, 1, 1, 1, 1];
        let compat = |i, j| pipe[i] == pipe[j];
        let (runs, cmds) = count_runs(pipe.len(), compat);
        assert_eq!((runs, cmds), (2, 7)); // [0×3] and [1×4]
    }

    #[test]
    fn parse_env_defaults_on_unless_exact_zero() {
        assert!(parse_env(None));
        assert!(parse_env(Some("")));
        assert!(parse_env(Some("1")));
        assert!(!parse_env(Some("0")));
    }
}
