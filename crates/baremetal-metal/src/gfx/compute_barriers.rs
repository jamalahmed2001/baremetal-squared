//! Scope selection and frame counts for barriers emitted by the pass encoder.

use super::Order;
use crate::backend::{BarrierBefore, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use crate::resources::Pass;
use baremetal_core::switches;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBarrierScope, MTLComputeCommandEncoder};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DependencyMode {
    Off,
    Verify,
    Elide,
}

pub(super) fn dependency_mode() -> DependencyMode {
    static MODE: OnceLock<DependencyMode> = OnceLock::new();
    *MODE.get_or_init(|| match switches::COMPUTE_DEP_BARRIERS.var().as_deref() {
        Ok("1") => DependencyMode::Elide,
        Ok("verify") => DependencyMode::Verify,
        _ => DependencyMode::Off,
    })
}

pub(super) fn exact_hazard_mode() -> DependencyMode {
    static MODE: OnceLock<DependencyMode> = OnceLock::new();
    *MODE.get_or_init(|| match switches::COMPUTE_EXACT_HAZARDS.var().as_deref() {
        Ok("1") => DependencyMode::Elide,
        Ok("verify") => DependencyMode::Verify,
        _ => DependencyMode::Off,
    })
}

pub fn track_compute_hazards() -> bool {
    frame_time::enabled() || exact_hazard_mode() != DependencyMode::Off
}

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Off,
    Narrow,
    Verify,
}

pub(super) struct ComputeBarriers {
    mode: Mode,
    enabled: bool,
    scope: MTLBarrierScope,
    verify_diff: bool,
    pass_buffer_only: bool,
    textures_dirty: std::cell::Cell<bool>,
    last_scope: std::cell::Cell<MTLBarrierScope>,
}

impl ComputeBarriers {
    pub(super) fn new(
        mode: Mode,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        enabled: bool,
    ) -> Self {
        let buffer_only = enabled
            && !matches!(mode, Mode::Off)
            && active.iter().all(|(d, _)| !d.heap_access.writes_textures);
        Self::for_pass(mode, enabled, buffer_only)
    }

    pub(super) fn boundary(recorded: BarrierBefore, before: bool, enabled: bool) -> BarrierBefore {
        if !before {
            return BarrierBefore::None;
        }
        if enabled {
            let metric = match recorded {
                BarrierBefore::None => Metric::ComputeBarriersSynthetic,
                BarrierBefore::Title => Metric::ComputeBarriersTitle,
                BarrierBefore::Required => Metric::ComputeBarriersList,
            };
            frame_time::count(metric, 1);
        }
        if recorded.is_set() {
            recorded
        } else {
            BarrierBefore::Required
        }
    }

    fn for_pass(mode: Mode, enabled: bool, buffer_only: bool) -> Self {
        let scope = if buffer_only && matches!(mode, Mode::Narrow) {
            MTLBarrierScope::Buffers
        } else {
            MTLBarrierScope::Buffers | MTLBarrierScope::Textures
        };
        Self {
            mode,
            enabled,
            scope,
            verify_diff: buffer_only && matches!(mode, Mode::Verify),
            pass_buffer_only: buffer_only,
            textures_dirty: std::cell::Cell::new(false),
            last_scope: std::cell::Cell::new(scope),
        }
    }

    pub(super) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        before: bool,
    ) {
        if self.enabled && before {
            let narrow = matches!(self.mode, Mode::Narrow)
                && (self.pass_buffer_only || !self.textures_dirty.get());
            let scope = if narrow {
                MTLBarrierScope::Buffers
            } else {
                MTLBarrierScope::Buffers | MTLBarrierScope::Textures
            };
            self.last_scope.set(scope);
            if !narrow {
                self.textures_dirty.set(false);
            }
            encoder.memoryBarrierWithScope(scope);
        }
    }

    pub(super) fn note_dispatch(&self, writes_textures: bool) {
        if writes_textures {
            self.textures_dirty.set(true);
        }
    }

    pub(super) fn record_dispatch(&self, before: bool) {
        if !frame_time::enabled() {
            return;
        }
        frame_time::count(Metric::Dispatches, 1);
        frame_time::count(Metric::ComputeDispatches, 1);
        if self.enabled && before {
            let metric = if self.last_scope.get().contains(MTLBarrierScope::Textures) {
                Metric::ComputeBarriersFull
            } else {
                Metric::ComputeBarriersBuffers
            };
            frame_time::count(metric, 1);
            if self.verify_diff {
                frame_time::count(Metric::ComputeBarriersVerifyDiff, 1);
            }
        }
    }
}

pub(super) fn order_before_pass(
    order: Option<&Order<'_>>,
    pass: &Pass<'_, Metal>,
    wave_has_render: &mut bool,
) {
    let (barrier, metric) = match pass {
        Pass::Compute(d) => (
            d.first().is_some_and(|x| x.barrier_before.is_set()),
            Some(Metric::ComputeBarrierPassBoundaries),
        ),
        // Consecutive render passes already order draws to the same target.
        Pass::Render(_) if *wave_has_render => (true, None),
        Pass::Render(rp) => (rp.barrier_before, Some(Metric::RenderBarrierPassBoundaries)),
        Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => (true, None),
    };
    if let Some(order) = order
        && barrier
    {
        let cuts_wave = order.barrier();
        *wave_has_render = false;
        if cuts_wave && let Some(metric) = metric {
            frame_time::count(metric, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_scope_requires_buffer_only_pass_and_opt_in() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        let scope = |mode, buffer_only| ComputeBarriers::for_pass(mode, true, buffer_only);
        assert_eq!(scope(Mode::Off, true).scope, full);
        assert_eq!(scope(Mode::Narrow, false).scope, full);
        assert_eq!(scope(Mode::Narrow, true).scope, MTLBarrierScope::Buffers);
        let verify = scope(Mode::Verify, true);
        assert_eq!(verify.scope, full);
        assert!(verify.verify_diff);
        assert!(!scope(Mode::Verify, false).verify_diff);
    }

    #[test]
    fn narrow_barriers_stay_buffer_scoped_until_a_texture_write() {
        let barriers = ComputeBarriers::for_pass(Mode::Narrow, true, false);
        assert!(!barriers.pass_buffer_only);
        // Before any texture UAV write, Narrow still emits Buffers-only (RO texture SRVs).
        assert!(!barriers.textures_dirty.get());
        barriers.note_dispatch(false);
        assert!(!barriers.textures_dirty.get());
        barriers.note_dispatch(true);
        assert!(barriers.textures_dirty.get());
    }
}
