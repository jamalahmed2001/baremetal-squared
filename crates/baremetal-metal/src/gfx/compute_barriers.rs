//! Scope selection and frame counts for barriers emitted by the pass encoder.

use super::Order;
use crate::backend::{BarrierBefore, Dispatch, HeapAccess};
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

/// `BAREMETAL_COMPUTE_PER_TEX_TRACK=1` (default off): narrow when owed root MTLTextures are disjoint.
pub(super) fn per_tex_track_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_PER_TEX_TRACK").as_deref() == Ok("1"))
}

/// `BAREMETAL_COMPUTE_RESOURCE_BARRIERS` (default ON unless `"0"`): per-buffer
/// `memoryBarrierWithResources` for narrowed synthetic buffer-only barriers (`srt54558 #252`).
pub(super) fn resource_barriers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_RESOURCE_BARRIERS").as_deref() != Ok("0"))
}

/// `BAREMETAL_COMPUTE_TEX_RESOURCE_BARRIERS=1` (default off): exact root MTLTexture (+ bound
/// child view) + buffer `memoryBarrierWithResources`. Heap-placed / buffer-backed textures
/// fail closed to `MTLBarrierScope::Textures`. `PER_TEX_TRACK=1` also enables this via
/// `compute_hazards::tex_resource_barriers_enabled`.
pub(super) fn tex_resource_barriers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_TEX_RESOURCE_BARRIERS").as_deref() == Ok("1"))
}

/// Exact typed-buffer flag (`srt54558 #211`); image-only sampling does not need texture L1 flush.
#[inline]
pub(super) fn dispatch_reads_textures_or_typed(d: &Dispatch<'_, Metal>) -> bool {
    d.heap_access.reads_typed_buffers
}

/// Fail-closed: no texture/typed UAV writes (`HeapAccess::default()` has `writes_textures = true`).
#[inline]
pub(super) fn shader_proven_no_texture_writes(access: &HeapAccess<'_>) -> bool {
    !access.writes_textures && !access.unbounded_texture_writes()
}

/// Fail-closed DXIL proof: `buffer_only` and no tex UAV / tex bindless SRV / typed reads.
/// `unbounded_buffers` alone is not a texture hazard.
#[inline]
pub(super) fn shader_proven_no_texture_hazard(access: &HeapAccess<'_>) -> bool {
    access.buffer_only
        && shader_proven_no_texture_writes(access)
        && !access.reads_typed_buffers
        && !access.unbounded_textures
}

/// Drop Textures scope when prior has no tex UAV writes or next is proven buffer-only.
#[inline]
pub(super) fn shader_metadata_allows_buffers_only_scope(
    prior: &HeapAccess<'_>,
    next: &HeapAccess<'_>,
) -> bool {
    shader_proven_no_texture_writes(prior) || shader_proven_no_texture_hazard(next)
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

/// Debt-aware scope: Textures-only when only tex debt is consumed; Buffers-only when only buf debt.
/// Callers must set `owed_textures` for #211 buffer→typed aliases (not only shader tex writes).
pub(super) fn scoped_barrier_scope(
    owed_buffers: bool,
    owed_textures: bool,
    next_needs_buffers: bool,
    next_needs_textures: bool,
) -> MTLBarrierScope {
    let need_buf = owed_buffers && next_needs_buffers;
    let need_tex = owed_textures && next_needs_textures;
    if need_buf && need_tex {
        MTLBarrierScope::Buffers | MTLBarrierScope::Textures
    } else if need_tex {
        MTLBarrierScope::Textures
    } else {
        MTLBarrierScope::Buffers
    }
}

/// Defer Textures flush across buffer-only waves (`owed_tex_write`); fail closed on tex/typed reads.
pub(super) fn wave_narrow_scope_deferred(
    _before: BarrierBefore,
    wave_wrote_textures: bool,
    next_wave_reads_textures_or_typed: bool,
    next_wave_buffer_only: bool,
) -> (MTLBarrierScope, bool) {
    let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
    if !wave_wrote_textures && !next_wave_reads_textures_or_typed {
        (MTLBarrierScope::Buffers, false)
    } else if wave_wrote_textures
        && next_wave_buffer_only
        && !next_wave_reads_textures_or_typed
    {
        (MTLBarrierScope::Buffers, true)
    } else {
        (full, false)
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
                BarrierBefore::TitleBuffers | BarrierBefore::Title | BarrierBefore::Aliasing => {
                    Metric::ComputeBarriersTitle
                }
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

/// Open fence wave: render and/or texture-writing compute (cut before a later render reads those textures).
#[derive(Default, Clone, Copy)]
pub(super) struct WaveState {
    pub(super) has_render: bool,
    pub(super) has_tex_compute_write: bool,
}

/// Pass facts for fence-wave cuts (Metal-free for unit tests).
#[derive(Clone, Copy)]
pub(super) enum WavePassInfo {
    Compute {
        barrier_before: bool,
        writes_textures: bool,
    },
    Render {
        barrier_before: bool,
    },
    AlwaysBarrier,
}

impl WavePassInfo {
    fn from_pass(pass: &Pass<'_, Metal>) -> Self {
        match pass {
            Pass::Compute(ds) => Self::Compute {
                barrier_before: ds.first().is_some_and(|x| x.barrier_before.is_set()),
                writes_textures: ds.iter().any(|d| d.heap_access.writes_textures),
            },
            Pass::Render(rp) => Self::Render {
                barrier_before: rp.barrier_before,
            },
            Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => {
                Self::AlwaysBarrier
            }
        }
    }
}

pub(super) fn wave_barrier_for(info: WavePassInfo, wave: &WaveState) -> (bool, Option<Metric>) {
    match info {
        WavePassInfo::Compute { barrier_before, .. } => (
            barrier_before,
            Some(Metric::ComputeBarrierPassBoundaries),
        ),
        // Consecutive renders, or render after texture-writing compute, must not overlap.
        WavePassInfo::Render { .. } if wave.has_render || wave.has_tex_compute_write => (true, None),
        WavePassInfo::Render { barrier_before } => {
            (barrier_before, Some(Metric::RenderBarrierPassBoundaries))
        }
        WavePassInfo::AlwaysBarrier => (true, None),
    }
}

pub(super) fn note_pass_in_wave(info: WavePassInfo, wave: &mut WaveState) {
    if let WavePassInfo::Compute {
        writes_textures: true,
        ..
    } = info
    {
        wave.has_tex_compute_write = true;
    }
}

pub(super) fn order_before_pass(
    order: Option<&Order<'_>>,
    pass: &Pass<'_, Metal>,
    wave: &mut WaveState,
) {
    let info = WavePassInfo::from_pass(pass);
    let (barrier, metric) = wave_barrier_for(info, wave);
    if let Some(order) = order
        && barrier
    {
        let cuts_wave = order.barrier();
        wave.has_render = false;
        wave.has_tex_compute_write = false;
        if cuts_wave && let Some(metric) = metric {
            frame_time::count(metric, 1);
        }
    }
    note_pass_in_wave(info, wave);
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
    fn shader_metadata_buffers_only_scope_fail_closed() {
        use crate::backend::HeapAccess;

        let buf_only = HeapAccess {
            all_stages: 0xff,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_buffers: true,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            root_cbv_reads: &[],
        };
        let tex_uav = HeapAccess {
            writes_textures: true,
            buffer_only: false,
            ..buf_only
        };
        let typed = HeapAccess {
            reads_typed_buffers: true,
            buffer_only: false,
            ..buf_only
        };
        let tex_bindless = HeapAccess {
            unbounded_textures: true,
            buffer_only: false,
            ..buf_only
        };
        let unknown = HeapAccess::default();

        assert!(shader_proven_no_texture_writes(&buf_only));
        assert!(shader_proven_no_texture_hazard(&buf_only));
        assert!(shader_metadata_allows_buffers_only_scope(&buf_only, &buf_only));
        assert!(shader_metadata_allows_buffers_only_scope(&buf_only, &tex_uav));
        assert!(shader_metadata_allows_buffers_only_scope(&tex_uav, &buf_only));

        assert!(!shader_proven_no_texture_writes(&tex_uav));
        assert!(!shader_proven_no_texture_hazard(&typed));
        assert!(!shader_proven_no_texture_hazard(&tex_bindless));
        assert!(!shader_proven_no_texture_hazard(&unknown));
        assert!(!shader_metadata_allows_buffers_only_scope(&tex_uav, &typed));
        assert!(!shader_metadata_allows_buffers_only_scope(&unknown, &unknown));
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
    fn wave_narrow_image_only_next_reads_narrows_to_buffers() {
        // Buffer-only write wave → next image-only (`!reads_typed_buffers`) → Buffers.
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Title, false, false),
            MTLBarrierScope::Buffers
        );
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Required, false, false),
            MTLBarrierScope::Buffers
        );
    }

    #[test]
    fn wave_narrow_typed_buffer_next_reads_keeps_full() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        // Buffer-only write wave → next reads typed buffers → full.
        assert_eq!(wave_narrow_scope(BarrierBefore::Title, false, true), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::TitleBuffers, false, true), full);
    }

    #[test]
    fn wave_narrow_texture_writing_wave_emits_buffers_and_textures() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        // Owed texture write since the last Textures barrier → keep full scope for ANY next.
        assert_eq!(wave_narrow_scope(BarrierBefore::Title, true, false), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::Required, true, false), full);
        assert_eq!(wave_narrow_scope(BarrierBefore::Required, true, true), full);
        // Upcoming wave may read typed buffers → keep full scope (even for TitleBuffers,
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
    fn wave_narrow_scope_deferred_covers_wrote_reads_buffer_only() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        let buf = MTLBarrierScope::Buffers;
        // (wrote, reads_tex_or_typed, buffer_only) → (scope, still_owed)
        let cases = [
            ((false, false, false), (buf, false)),
            ((false, false, true), (buf, false)),
            ((false, true, false), (full, false)),
            ((false, true, true), (full, false)),
            ((true, false, false), (full, false)), // fail closed: not buffer-only
            ((true, false, true), (buf, true)),    // defer Textures across buffer-only
            ((true, true, false), (full, false)),
            ((true, true, true), (full, false)), // fail closed: next may read tex/typed
        ];
        for ((wrote, reads, buffer_only), (want_scope, want_owed)) in cases {
            let (scope, owed) = wave_narrow_scope_deferred(
                BarrierBefore::Title,
                wrote,
                reads,
                buffer_only,
            );
            assert_eq!(
                (scope, owed),
                (want_scope, want_owed),
                "wrote={wrote} reads={reads} buffer_only={buffer_only}"
            );
        }
    }

    #[test]
    fn scoped_barrier_scope_buffers_textures_or_full_by_debt() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        let buf = MTLBarrierScope::Buffers;
        let tex = MTLBarrierScope::Textures;
        // (owed_buf, owed_tex, next_buf, next_tex) → scope
        assert_eq!(scoped_barrier_scope(true, false, true, false), buf);
        assert_eq!(scoped_barrier_scope(true, false, true, true), buf);
        assert_eq!(scoped_barrier_scope(false, true, false, true), tex);
        assert_eq!(scoped_barrier_scope(true, true, true, true), full);
        assert_eq!(scoped_barrier_scope(false, false, true, true), buf);
        // #211: buffer write debt counted as owed_textures when next reads typed.
        assert_eq!(scoped_barrier_scope(true, true, true, true), full);
        assert_eq!(scoped_barrier_scope(false, true, true, true), tex);
    }

    #[test]
    fn resource_barriers_gate_defaults_on() {
        // Default ON unless env is exactly "0" (OnceLock; value stable for the process).
        let off = std::env::var("BAREMETAL_COMPUTE_RESOURCE_BARRIERS").as_deref() == Ok("0");
        assert_eq!(resource_barriers_enabled(), !off);
    }

    #[test]
    fn tex_resource_barriers_gate_defaults_off() {
        // Default OFF unless env is exactly "1" (OnceLock; value stable for the process).
        // Note: `compute_hazards::tex_resource_barriers_enabled` also turns on under PER_TEX_TRACK.
        let on = std::env::var("BAREMETAL_COMPUTE_TEX_RESOURCE_BARRIERS").as_deref() == Ok("1");
        assert_eq!(tex_resource_barriers_enabled(), on);
    }

    #[test]
    fn wave_narrow_scope_deferred_buffers_only_preserves_tex_debt() {
        let buf = MTLBarrierScope::Buffers;
        let (scope, owed) = wave_narrow_scope_deferred(BarrierBefore::Title, true, false, true);
        assert_eq!(scope, buf);
        assert!(owed, "buffer-only next must keep owed tex debt for a later flush");
    }

    #[test]
    fn texture_writing_compute_then_render_cuts_wave() {
        let mut wave = WaveState::default();
        let compute = WavePassInfo::Compute {
            barrier_before: false,
            writes_textures: true,
        };
        let (barrier, _) = wave_barrier_for(compute, &wave);
        assert!(!barrier, "buffer/texture compute without barrier_before stays in the wave");
        note_pass_in_wave(compute, &mut wave);
        assert!(wave.has_tex_compute_write);

        let render = WavePassInfo::Render {
            barrier_before: false,
        };
        let (barrier, _) = wave_barrier_for(render, &wave);
        assert!(
            barrier,
            "render after texture-writing compute must cut so GI/shadow reads wait"
        );
    }

    #[test]
    fn buffer_only_compute_then_render_keeps_overlap() {
        let mut wave = WaveState::default();
        let compute = WavePassInfo::Compute {
            barrier_before: false,
            writes_textures: false,
        };
        let (barrier, _) = wave_barrier_for(compute, &wave);
        assert!(!barrier);
        note_pass_in_wave(compute, &mut wave);
        assert!(!wave.has_tex_compute_write);

        let render = WavePassInfo::Render {
            barrier_before: false,
        };
        let (barrier, _) = wave_barrier_for(render, &wave);
        assert!(
            !barrier,
            "buffer-only compute may overlap the following render"
        );
    }

    #[test]
    fn render_then_compute_keeps_overlap() {
        let wave = WaveState {
            has_render: true,
            has_tex_compute_write: false,
        };
        let compute = WavePassInfo::Compute {
            barrier_before: false,
            writes_textures: true,
        };
        let (barrier, _) = wave_barrier_for(compute, &wave);
        assert!(
            !barrier,
            "render then compute without barrier_before keeps GPU overlap"
        );
    }
}
