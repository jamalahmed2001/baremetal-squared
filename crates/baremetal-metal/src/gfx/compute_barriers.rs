//! Scope selection and frame counts for barriers emitted by the pass encoder.

use super::Order;
use crate::backend::{BarrierBefore, Dispatch, HeapAccess};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use crate::resources::Pass;
use baremetal_core::switches;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBarrierScope, MTLComputeCommandEncoder};
use std::collections::VecDeque;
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

fn full_scope() -> MTLBarrierScope {
    MTLBarrierScope::Buffers | MTLBarrierScope::Textures
}

/// `BAREMETAL_BVH_PARALLEL_WAVES=1`: enable per-barrier Buffers scope for title-memory-only waves.
fn bvh_parallel_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_BVH_PARALLEL_WAVES").as_deref() == Ok("1"))
}

/// Texture UAV, bindless, all-writes, or pool-pair alias writes → full Buffers|Textures.
/// Bindless/`buffer_only` still forces Textures: DXIL cannot prove placed-resource aliases.
/// Title-memory (`has_root_buffers`) stays Buffers-scoped — never omit that barrier in hazards.
fn access_forces_full_scope(access: &HeapAccess<'_>) -> bool {
    access.writes_textures
        || access.all_writes
        || access.all_stages != 0
        || access.ranges.iter().any(|r| r.pool_pairs && r.writes)
}

/// One flag per emitted barrier: `true` → full L2 scope, `false` → buffer-only (Rules 3–4).
fn exact_barrier_full_flags(
    waves: impl IntoIterator<Item = (bool /* barrier */, bool /* forces_full */)>,
) -> VecDeque<bool> {
    let mut out = VecDeque::new();
    let mut prior_full = false;
    for (is_barrier, forces_full) in waves {
        if is_barrier {
            out.push_back(prior_full);
            prior_full = false;
        }
        prior_full |= forces_full;
    }
    out
}

pub(super) struct ComputeBarriers {
    mode: Mode,
    enabled: bool,
    scope: MTLBarrierScope,
    verify_diff: bool,
    pass_buffer_only: bool,
    textures_dirty: std::cell::Cell<bool>,
    last_scope: std::cell::Cell<MTLBarrierScope>,
    /// When `BAREMETAL_COMPUTE_EXACT_HAZARDS=1`, per-barrier full-scope decisions (Rule 3/4).
    exact_full: Option<std::cell::RefCell<VecDeque<bool>>>,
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
        // Exact-hazard elide, or BVH parallel waves: narrow proven buffer/title-memory barriers.
        // Fail closed to Textures|Buffers whenever any wave forces full scope (textures/bindless).
        let exact_full = (exact_hazard_mode() == DependencyMode::Elide || bvh_parallel_waves())
            .then(|| {
                exact_barrier_full_flags(active.iter().map(|(d, before)| {
                    (before.is_set(), access_forces_full_scope(&d.heap_access))
                }))
            });
        Self::for_pass(mode, enabled, buffer_only, exact_full)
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

    fn for_pass(
        mode: Mode,
        enabled: bool,
        buffer_only: bool,
        exact_full: Option<VecDeque<bool>>,
    ) -> Self {
        let scope = if buffer_only && matches!(mode, Mode::Narrow) {
            MTLBarrierScope::Buffers
        } else {
            full_scope()
        };
        Self {
            mode,
            enabled,
            scope,
            verify_diff: buffer_only && matches!(mode, Mode::Verify),
            pass_buffer_only: buffer_only,
            textures_dirty: std::cell::Cell::new(false),
            last_scope: std::cell::Cell::new(scope),
            exact_full: exact_full.map(std::cell::RefCell::new),
        }
    }

    fn next_scope(&self) -> MTLBarrierScope {
        if let Some(queue) = &self.exact_full {
            // Fail closed: a missing flag means full Buffers|Textures.
            let full = queue.borrow_mut().pop_front().unwrap_or(true);
            return if full {
                full_scope()
            } else {
                MTLBarrierScope::Buffers
            };
        }
        let narrow = matches!(self.mode, Mode::Narrow)
            && (self.pass_buffer_only || !self.textures_dirty.get());
        if narrow {
            MTLBarrierScope::Buffers
        } else {
            full_scope()
        }
    }

    pub(super) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        before: bool,
    ) {
        if self.enabled && before {
            let scope = self.next_scope();
            self.last_scope.set(scope);
            if scope.contains(MTLBarrierScope::Textures) {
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
        Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => {
            (true, None)
        }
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
    use crate::backend::HeapRange;

    fn access(
        writes_textures: bool,
        all_writes: bool,
        all_stages: u8,
        buffer_writes: bool,
    ) -> HeapAccess<'static> {
        static WRITE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        static READ: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        HeapAccess {
            all_stages,
            all_writes,
            ranges: if buffer_writes { &WRITE } else { &READ },
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: !writes_textures,
            writes_textures,
            has_root_buffers: false,
        }
    }

    #[test]
    fn barrier_scope_requires_buffer_only_pass_and_opt_in() {
        let scope = |mode, buffer_only| ComputeBarriers::for_pass(mode, true, buffer_only, None);
        assert_eq!(scope(Mode::Off, true).scope, full_scope());
        assert_eq!(scope(Mode::Narrow, false).scope, full_scope());
        assert_eq!(scope(Mode::Narrow, true).scope, MTLBarrierScope::Buffers);
        let verify = scope(Mode::Verify, true);
        assert_eq!(verify.scope, full_scope());
        assert!(verify.verify_diff);
        assert!(!scope(Mode::Verify, false).verify_diff);
    }

    #[test]
    fn narrow_barriers_stay_buffer_scoped_until_a_texture_write() {
        let barriers = ComputeBarriers::for_pass(Mode::Narrow, true, false, None);
        assert!(!barriers.pass_buffer_only);
        // Before any texture UAV write, Narrow still emits Buffers-only (RO texture SRVs).
        assert!(!barriers.textures_dirty.get());
        barriers.note_dispatch(false);
        assert!(!barriers.textures_dirty.get());
        barriers.note_dispatch(true);
        assert!(barriers.textures_dirty.get());
    }

    #[test]
    fn access_forces_full_scope_on_texture_bindless_or_all_writes() {
        assert!(!access_forces_full_scope(&access(false, false, 0, true)));
        assert!(access_forces_full_scope(&access(true, false, 0, false)));
        assert!(access_forces_full_scope(&access(false, true, 0, false)));
        // Bindless may hit texture-aliased memory even when DXIL says buffer_only.
        let buffer_only_bindless = access(false, false, 1, true);
        assert!(buffer_only_bindless.buffer_only);
        assert!(access_forces_full_scope(&buffer_only_bindless));
        let mut tex_bindless = access(false, false, 1, false);
        tex_bindless.buffer_only = false;
        assert!(access_forces_full_scope(&tex_bindless));
    }

    #[test]
    fn access_forces_full_scope_on_pool_pair_alias_writes() {
        static POOL_WRITE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }];
        let mut alias = access(false, false, 0, true);
        alias.ranges = &POOL_WRITE;
        alias.buffer_only = true;
        assert!(access_forces_full_scope(&alias));
        static POOL_READ: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: true,
        }];
        alias.ranges = &POOL_READ;
        assert!(!access_forces_full_scope(&alias));
    }

    #[test]
    fn pure_read_to_read_access_never_forces_full_scope() {
        // Mirrors skipping pure READ->READ compute barriers: no write flag on either side.
        let read = access(false, false, 0, false);
        assert!(!read.writes_textures);
        assert!(!read.all_writes);
        assert_eq!(read.all_stages, 0);
        assert!(!access_forces_full_scope(&read));
    }

    #[test]
    fn exact_rule3_narrows_buffer_only_conflicts_to_buffers_scope() {
        // Wave0 writes a buffer; barrier before wave1 → buffer-only (not Textures).
        let flags = exact_barrier_full_flags([
            (false, false), // dispatch 0: buffer write only
            (true, false),  // title barrier then buffer-only dispatch
            (true, false),
        ]);
        assert_eq!(flags, VecDeque::from([false, false]));

        let barriers =
            ComputeBarriers::for_pass(Mode::Off, true, false, Some(flags));
        assert_eq!(barriers.next_scope(), MTLBarrierScope::Buffers);
        assert_eq!(barriers.next_scope(), MTLBarrierScope::Buffers);
        // Fail closed once the queue is drained.
        assert_eq!(barriers.next_scope(), full_scope());
    }

    #[test]
    fn exact_rule4_emits_full_scope_after_texture_or_bindless_writes() {
        let flags = exact_barrier_full_flags([
            (false, true), // texture / bindless / all-writes
            (true, false), // next barrier must be full
            (false, false),
            (true, false), // prior wave was buffer-only → narrow
        ]);
        assert_eq!(flags, VecDeque::from([true, false]));

        let barriers = ComputeBarriers::for_pass(Mode::Off, true, false, Some(flags));
        assert_eq!(barriers.next_scope(), full_scope());
        assert_eq!(barriers.next_scope(), MTLBarrierScope::Buffers);
    }

    #[test]
    fn exact_zero_write_prior_wave_still_narrows_when_barrier_remains() {
        // No prior writes → barrier (e.g. Required list) does not need a texture flush.
        let flags = exact_barrier_full_flags([(false, false), (true, false)]);
        assert_eq!(flags, VecDeque::from([false]));
    }

    #[test]
    fn title_memory_root_buffers_keep_buffers_scope_not_omitted() {
        // BVH builder / RTGI page-table stores: has_root_buffers, no texture UAV.
        let title = access(false, false, 0, true);
        let mut title = title;
        title.has_root_buffers = true;
        assert!(!access_forces_full_scope(&title));
        let flags = exact_barrier_full_flags([
            (false, access_forces_full_scope(&title)),
            (true, false), // RAW/WAW barrier before next title-memory wave
        ]);
        assert_eq!(flags, VecDeque::from([false]));
        let barriers = ComputeBarriers::for_pass(Mode::Off, true, false, Some(flags));
        assert_eq!(barriers.next_scope(), MTLBarrierScope::Buffers);
        assert!(barriers.next_scope().contains(MTLBarrierScope::Buffers));
    }

    #[test]
    fn bvh_parallel_waves_title_memory_only_narrows_to_buffers() {
        // Pure title-memory BVH waves: no texture → Buffers. Texture write → full.
        let mut title = access(false, false, 0, true);
        title.has_root_buffers = true;
        assert!(!access_forces_full_scope(&title));
        let narrow = exact_barrier_full_flags([
            (false, access_forces_full_scope(&title)),
            (true, access_forces_full_scope(&title)),
            (false, access_forces_full_scope(&title)),
        ]);
        assert_eq!(narrow, VecDeque::from([false]));
        let mixed = exact_barrier_full_flags([
            (false, true), // texture / bindless prior wave
            (true, false),
        ]);
        assert_eq!(mixed, VecDeque::from([true]));
        let barriers = ComputeBarriers::for_pass(Mode::Off, true, false, Some(mixed));
        assert_eq!(barriers.next_scope(), full_scope());
    }
}
