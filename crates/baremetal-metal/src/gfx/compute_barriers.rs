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
    *MODE.get_or_init(|| match switches::COMPUTE_EXACT_HAZARDS.value().as_str() {
        "1" => DependencyMode::Elide,
        "verify" => DependencyMode::Verify,
        _ => DependencyMode::Off,
    })
}

pub fn track_compute_hazards() -> bool {
    frame_time::enabled() || exact_hazard_mode() != DependencyMode::Off
}

/// `BAREMETAL_COMPUTE_WAVE_NARROW=1`: per-wave barrier narrowing (default off).
pub(super) fn wave_narrow_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_WAVE_NARROW").as_deref() == Ok("1"))
}

/// `BAREMETAL_COMPUTE_RESOURCE_BARRIERS` (default ON unless `"0"`): per-buffer
/// `memoryBarrierWithResources` for narrowed synthetic buffer-only barriers (`srt54558 #252`).
pub(super) fn resource_barriers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_RESOURCE_BARRIERS").as_deref() != Ok("0"))
}

/// No typed-buffer flag on `HeapAccess`/`Pipeline`; `!buffer_only` is the sound proxy.
#[inline]
pub(super) fn dispatch_reads_textures_or_typed(d: &Dispatch<'_, Metal>) -> bool {
    !d.heap_access.buffer_only
}

/// Buffers only when (!owed tex write && !next wave needs tex/typed inval); else full.
/// On Apple AGX, D3D12 typed buffers use the texture L1 cache (`srt54558 #211`), so even
/// `TitleBuffers` must include `Textures` whenever the next wave may read textures/typed views.
pub(super) fn wave_narrow_scope(
    _before: BarrierBefore,
    wave_wrote_textures: bool,
    next_wave_reads_textures_or_typed: bool,
) -> MTLBarrierScope {
    let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
    if !wave_wrote_textures && !next_wave_reads_textures_or_typed {
        MTLBarrierScope::Buffers
    } else {
        full
    }
}

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Off,
    Narrow,
    Verify,
}

pub(super) struct ComputeBarriers {
    enabled: bool,
    scope: MTLBarrierScope,
    verify_diff: bool,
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
                BarrierBefore::TitleBuffers | BarrierBefore::Title => Metric::ComputeBarriersTitle,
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
        // Gates use only buffers. Requiring the entire encoder to use only buffers
        // also covers reads before later writes and aliases through texture views.
        Self {
            enabled,
            scope: if buffer_only && matches!(mode, Mode::Narrow) {
                MTLBarrierScope::Buffers
            } else {
                MTLBarrierScope::Buffers | MTLBarrierScope::Textures
            },
            verify_diff: buffer_only && matches!(mode, Mode::Verify),
        }
    }

    pub(super) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        before: bool,
    ) {
        if self.enabled && before {
            encoder.memoryBarrierWithScope(self.scope);
        }
    }

    pub(super) fn record_dispatch(&self, before: bool) {
        if !frame_time::enabled() {
            return;
        }
        frame_time::count(Metric::Dispatches, 1);
        frame_time::count(Metric::ComputeDispatches, 1);
        if self.enabled && before {
            let metric = if self.scope.contains(MTLBarrierScope::Textures) {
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
    fn wave_narrow_buffer_only_wave_emits_buffers() {
        let scope = wave_narrow_scope(BarrierBefore::Title, false, false);
        assert_eq!(scope, MTLBarrierScope::Buffers);
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Required, false, false),
            MTLBarrierScope::Buffers
        );
        assert_eq!(
            wave_narrow_scope(BarrierBefore::TitleBuffers, false, false),
            MTLBarrierScope::Buffers
        );
    }

    #[test]
    fn wave_narrow_texture_writing_wave_emits_buffers_and_textures() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        // Owed texture write since the last Textures barrier → keep full scope.
        assert_eq!(wave_narrow_scope(BarrierBefore::Title, true, false), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::Required, true, false), full);
        // Upcoming wave may read textures/typed buffers → keep full scope (even for TitleBuffers,
        // because AGX caches D3D12 typed buffers in texture L1: srt54558 #211).
        assert_eq!(wave_narrow_scope(BarrierBefore::Title, false, true), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::TitleBuffers, false, true), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::TitleBuffers, true, true), full);
    }

    #[test]
    fn wave_narrow_buffer_only_after_texture_barrier_emits_buffers() {
        // After a Textures barrier the owed write is cleared; a later buffer-only wave narrows.
        let mut wave_wrote_textures = true;
        let full = wave_narrow_scope(BarrierBefore::Title, wave_wrote_textures, false);
        assert_eq!(full, MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
        if full.contains(MTLBarrierScope::Textures) {
            wave_wrote_textures = false;
        }
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Required, wave_wrote_textures, false),
            MTLBarrierScope::Buffers
        );
    }

    #[test]
    fn resource_barriers_gate_defaults_on() {
        // Default ON unless env is exactly "0" (OnceLock; value stable for the process).
        let off = std::env::var("BAREMETAL_COMPUTE_RESOURCE_BARRIERS").as_deref() == Ok("0");
        assert_eq!(resource_barriers_enabled(), !off);
    }
}
