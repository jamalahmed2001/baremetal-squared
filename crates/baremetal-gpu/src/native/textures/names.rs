use baremetal_core::fast_hash::FxHashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use baremetal_backend::resources::PresentBackend;
use baremetal_metal::metal::Metal;

use super::super::host::DescriptorBackend;
use super::super::title::Wait;
use super::{NativeList, Title};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    On,
    Verify,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::NAMES_ONCE_A_FRAME.value().as_str() {
            "1" => Mode::On,
            "verify" => Mode::Verify,
            _ => Mode::Off,
        }
    })
}

#[derive(Default)]
pub(super) struct FrameNames {
    frame: u64,
    give_ups: u64,
    pub(super) keys: FxHashSet<usize>,
    // SUBMIT_ORDER permits only one cached submission between sync and queue handoff.
    pub(super) in_flight: bool,
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(in crate::native) fn names_for_frame(
        &mut self,
        frame: u64,
        mode: Mode,
        scan: impl FnOnce(&Self) -> FxHashSet<usize>,
    ) -> FxHashSet<usize> {
        let give_ups = self.host.texture_give_ups();
        let budget = &mut self.budget;
        let budget_due = budget.limit > 0
            && budget.live > budget.limit
            && budget.serial.saturating_add(1) >= budget.next_check;
        let cached = &budget.frame_names;
        if frame == 0
            || frame != cached.frame
            || give_ups != cached.give_ups
            || budget_due
            || budget.trace_due()
        {
            let keys = scan(self);
            self.realize_names(&keys);
            let fast = super::bake::scan_fast_mode() == super::bake::FastMode::On;
            if fast {
                // Same as a later cache hit under BAKE_SCAN_FAST: in_flight covers is_named; no clone.
                let cached = &mut self.budget.frame_names;
                cached.frame = frame;
                cached.give_ups = give_ups;
                cached.keys = keys;
                cached.in_flight = true;
                return FxHashSet::default();
            }
            self.pin_names(&keys);
            let cached = &mut self.budget.frame_names;
            cached.frame = frame;
            cached.give_ups = give_ups;
            cached.keys.clone_from(&keys);
            return keys;
        }

        if mode == Mode::Verify {
            let full = scan(self);
            let cached = &self.budget.frame_names.keys;
            let missing = full.difference(cached).count();
            static WARNED: AtomicBool = AtomicBool::new(false);
            if missing > 0 && !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    missing,
                    full = full.len(),
                    cached = cached.len(),
                    "frame texture names omitted keys from the full scan"
                );
            }
        }

        // Plain stores can add names without any host notification. Protect unknown names by
        // deferring reclamation through queue handoff, even if sync brings us over budget.
        // Bindless discovery and the existing wanted queue still make textures during sync.
        self.budget.frame_names.in_flight = true;
        if super::bake::scan_fast_mode() == super::bake::FastMode::On {
            return FxHashSet::default();
        }
        // Move the cached set out (no clone): pins keep `is_named` true until handoff, and
        // `finish_submission_names` puts the same set back for the next submission of the frame.
        let keys = std::mem::take(&mut self.budget.frame_names.keys);
        self.pin_names(&keys);
        keys
    }

    pub(in crate::native) fn finish_submission_names(&mut self, named: FxHashSet<usize>) {
        // BAKE_SCAN_FAST returns no pins from names_for_frame; keep in_flight so is_named still
        // covers the cached key set until the next names_for_frame (async begin_sync/give_up
        // otherwise reclaims mid-frame and bake later sees mir=none).
        let keep_inflight = named.is_empty()
            && super::bake::scan_fast_mode() == super::bake::FastMode::On
            && !self.budget.frame_names.keys.is_empty();
        let restore = self.budget.frame_names.keys.is_empty()
            && self.budget.frame_names.frame != 0
            && !named.is_empty();
        if restore {
            for &key in &named {
                if let Some(n) = self.budget.named.get_mut(&key) {
                    *n -= 1;
                    if *n == 0 {
                        self.budget.named.remove(&key);
                    }
                }
            }
            self.budget.frame_names.keys = named;
        } else if !named.is_empty() {
            self.let_named_go(named);
        }
        if !keep_inflight {
            self.budget.frame_names.in_flight = false;
        }
    }

    #[cfg(test)]
    pub(in crate::native) fn name_pins(&self, key: usize) -> u32 {
        self.budget
            .named
            .get(&key)
            .copied()
            .unwrap_or(0)
            .max(u32::from(
                self.budget.frame_names.in_flight && self.budget.frame_names.keys.contains(&key),
            ))
    }
}

impl Title<Metal> {
    pub(in crate::native) fn keep_submission_names(
        &mut self,
        lists: &super::super::glue::Lists,
        prepared_bake: Option<super::super::packet_prep::bake::PreparedBake>,
        _build: impl FnOnce(&Self) -> Vec<(NativeList<Metal>, Vec<Wait>)>,
    ) -> FxHashSet<usize> {
        let mode = mode();
        let named = {
            let _frame_names = baremetal_metal::frame_time::Timer::new(
                baremetal_metal::frame_time::Metric::SyncNamedFrameNames,
            );
            if mode == Mode::Off {
                if self.names_wanted() {
                    let keys = super::super::list_local::scan_names_for_lists(self, lists);
                    self.realize_names(&keys);
                    self.pin_names(&keys);
                    keys
                } else {
                    FxHashSet::default()
                }
            } else {
                self.names_for_frame(crate::frame::current(), mode, |t| {
                    super::super::list_local::scan_names_for_lists(t, lists)
                })
            }
        };
        if !super::super::packet_prep::bake::apply(self, lists, prepared_bake) {
            super::super::list_local::keep_heap_draw_sources_for_lists(self, lists);
        }
        named
    }
}
