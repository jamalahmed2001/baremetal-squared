//! Fences for the ray-tracing structure builder's programs
//! ([`Options::builder_fenced`](crate::emit::Options); the fence half of #422's
//! port of bulbulogludemir's VIctory-Metal fork, with his permission, #920).
//! The host sets the option for the builder's own compute programs only.
//!
//! The builder's top-level pass builds its tree from the leaves up: a group
//! spins on words another group stores and reads what a sibling's group wrote
//! before their shared atomic, with coherent (`glc`, `dlc`) loads that bypass
//! the console's per-core caches. On a host GPU the builder dispatches as many
//! groups as the Metal scheduler runs at once, so one group's plain reads can
//! run before another group's writes to the same words are visible (#920): it
//! reads a stale node or record address and writes child bounds through it.
//! Here each buffer or global atomic of such a program stands between two
//! global memory fences, and each coherent load follows one (which also keeps
//! a poll's load inside its loop).

use super::*;

impl Lower<'_> {
    /// Whether instruction `name` is an atomic fenced on both sides.
    pub(super) fn builder_fenced(&self, name: &str) -> bool {
        self.x.builder_fenced
            && (name.starts_with("buffer_atomic") || name.starts_with("global_atomic"))
    }

    /// Whether `inst` is a coherent buffer or global load (`glc` or `dlc`), fenced before.
    pub(super) fn builder_coherent_load(&self, inst: &Inst) -> bool {
        if !self.x.builder_fenced {
            return false;
        }
        let name = inst.name();
        match &inst.fields {
            Fields::Buffer { cache, .. } => {
                name.starts_with("buffer_load") && (cache.glc || cache.dlc)
            }
            Fields::Flat { cache, .. } => {
                name.starts_with("global_load") && (cache.glc || cache.dlc)
            }
            _ => false,
        }
    }

    /// A global memory fence (DXIL barrier mode 2, with the group's fence where the stage has
    /// groups).
    pub(super) fn builder_fence(&mut self) {
        let mode = if matches!(self.x.native.stage, HwStage::Cs | HwStage::Ms) {
            2 | 8
        } else {
            2
        };
        let (mode, void) = (self.s.m.i32(mode), self.s.t.void);
        self.s
            .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }
}
