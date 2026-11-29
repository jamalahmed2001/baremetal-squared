//! `VICTORY_INDIRECT_COMMANDS=1`: coalesce direct compute runs into one `executeCommandsInBuffer`.
//! ICBs are pooled and reused (`IcbPool`) — Metal cannot recommit an `MTLCommandBuffer`, so the
//! retained ICB is the Mac-native reuse form for repeated same-pipeline direct runs.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::cell::RefCell;

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;
type Icb = Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>;

/// Whether `VICTORY_INDIRECT_COMMANDS=1` (default off).
pub fn env_enabled() -> bool {
    std::env::var("VICTORY_INDIRECT_COMMANDS").is_ok_and(|v| v.trim() == "1")
}

/// Free-list of compute ICBs keyed by `maxCommandCount` (power-of-two buckets).
/// In-flight ICBs stay alive until their command buffer finishes (`hold` / `reclaim`).
#[derive(Default)]
pub struct IcbPool {
    /// `(capacity, icb)` free entries; capacity is ≥ the request when taken.
    free: RefCell<Vec<(usize, Icb)>>,
    /// `(work_mark, icb)` still referenced by a committed command buffer.
    inflight: RefCell<Vec<(u64, Icb)>>,
}

impl IcbPool {
    /// Take an ICB that holds at least `need` commands (allocates a new power-of-two when empty).
    pub fn take(&self, dev: &Dev, need: usize) -> Result<Icb, String> {
        let need = need.max(1);
        let mut free = self.free.borrow_mut();
        if let Some(i) = free.iter().position(|&(cap, _)| cap >= need) {
            let (_cap, icb) = free.swap_remove(i);
            // SAFETY: range is within `icb.size()`; slots are re-encoded before execute.
            unsafe {
                icb.resetWithRange(NSRange {
                    location: 0,
                    length: need.min(icb.size()),
                });
            }
            return Ok(icb);
        }
        drop(free);
        let cap = need.next_power_of_two().max(8);
        make_compute_icb(dev, cap)
    }

    /// Keep `icb` until command buffers made before `mark` have finished (then [`Self::reclaim`]).
    pub fn hold(&self, mark: u64, icb: Icb) {
        self.inflight.borrow_mut().push((mark, icb));
    }

    /// Move finished ICBs back to the free list. `done(mark)` is [`crate::gfx::work_done`].
    pub fn reclaim(&self, done: impl Fn(u64) -> bool) {
        let mut inflight = self.inflight.borrow_mut();
        if inflight.is_empty() {
            return;
        }
        let mut free = self.free.borrow_mut();
        let mut i = 0;
        while i < inflight.len() {
            if done(inflight[i].0) {
                let (_, icb) = inflight.swap_remove(i);
                if free.len() < 64 {
                    free.push((icb.size(), icb));
                }
            } else {
                i += 1;
            }
        }
    }
}

/// Compute ICB: inherit pipeline; each slot binds its own buffers (`inheritBuffers = false`).
pub fn make_compute_icb(dev: &Dev, max_commands: usize) -> Result<Icb, String> {
    let d = MTLIndirectCommandBufferDescriptor::new();
    d.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
    d.setInheritPipelineState(true);
    // Different root bytes per dispatch (bulk hash×N) still coalesce when each slot binds itself.
    d.setInheritBuffers(false);
    d.setMaxKernelBufferBindCount(31);
    // SAFETY: ConcurrentDispatch only; max_commands > 0. Private: GPU command storage, no CPU map.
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
    fn icb_pool_reuses_after_reclaim() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let pool = IcbPool::default();
        let a = pool.take(&dev, 8).expect("take");
        let ptr = Retained::as_ptr(&a) as usize;
        pool.hold(1, a);
        pool.reclaim(|_| false);
        let other = pool.take(&dev, 8).expect("alloc while held");
        assert_ne!(Retained::as_ptr(&other) as usize, ptr, "in-flight ICB is not reused");
        pool.hold(2, other);
        pool.reclaim(|m| m == 1);
        let b = pool.take(&dev, 5).expect("reuse");
        assert_eq!(Retained::as_ptr(&b) as usize, ptr, "pool returns the reclaimed ICB");
        pool.hold(3, b);
        pool.reclaim(|_| true);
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
}
