use baremetal_core::fast_hash::HashSet;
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
    pub(super) keys: HashSet<usize>,
    // SUBMIT_ORDER permits only one cached submission between sync and queue handoff.
    pub(super) in_flight: bool,
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Submission-time frame-name scan and pinning. Short-circuits when unlimited budget
    /// (`budget.limit == 0`), nothing evicted, no trace due, and no unprotected covered copies
    /// require pinning (`!self.names_wanted()`).
    pub(in crate::native) fn submission_names(
        &mut self,
        frame: u64,
        mode: Mode,
        scan: impl FnOnce(&Self) -> HashSet<usize>,
    ) -> HashSet<usize> {
        if self.budget.limit == 0
            && !self.host.any_evicted()
            && !self.budget.trace_due()
            && !(self.covered_clear && self.covered_needs_names())
        {
            return HashSet::default();
        }
        if mode == Mode::Off {
            if self.names_wanted() {
                let keys = scan(self);
                self.realize_names(&keys);
                self.pin_names(&keys);
                keys
            } else {
                HashSet::default()
            }
        } else {
            self.names_for_frame(frame, mode, scan)
        }
    }

    pub(in crate::native) fn names_for_frame(
        &mut self,
        frame: u64,
        mode: Mode,
        scan: impl FnOnce(&Self) -> HashSet<usize>,
    ) -> HashSet<usize> {
        let give_ups = self.host.texture_give_ups();
        let budget = &mut self.budget;
        let budget_due = budget.check_due(frame, budget.serial.saturating_add(1));
        let cached = &budget.frame_names;
        if frame == 0
            || frame != cached.frame
            || give_ups != cached.give_ups
            || budget_due
            || budget.trace_due()
        {
            let keys = scan(self);
            self.realize_names(&keys);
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
        // Fast scan path: `in_flight` alone keeps cached keys pinned until handoff (no HashSet clone).
        if super::bake::scan_fast_mode() == super::bake::FastMode::On {
            return HashSet::default();
        }
        let keys = self.budget.frame_names.keys.clone();
        self.pin_names(&keys);
        keys
    }

    pub(in crate::native) fn finish_submission_names(&mut self, named: HashSet<usize>) {
        if !named.is_empty() {
            self.let_named_go(named);
        }
        self.budget.frame_names.in_flight = false;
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
    ) -> HashSet<usize> {
        let mode = mode();
        let named = {
            let _frame_names = baremetal_metal::frame_time::Timer::new(
                baremetal_metal::frame_time::Metric::SyncNamedFrameNames,
            );
            self.submission_names(crate::frame::current(), mode, |t| {
                super::super::list_local::scan_names_for_lists(t, lists)
            })
        };
        if !super::super::packet_prep::bake::apply(self, lists, prepared_bake) {
            super::super::list_local::keep_heap_draw_sources_for_lists(self, lists);
        } else if !self.held.is_empty() {
            // Packet covered lists only; held still needs TITLE.
            super::super::list_local::keep_held_draw_sources(self);
        }
        named
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::CoveredCopies;

    #[test]
    fn submission_names_short_circuits_with_unlimited_budget_and_runs_when_needed() {
        let mut f = CoveredCopies::new();
        let old = f.place(0, 32);
        let heap = f.show(old);
        let t = &mut f.title;
        assert_eq!(t.budget.limit, 0);
        assert!(!t.host.any_evicted());
        assert!(!t.budget.trace_due());

        // Unlimited budget + no evictions + no covered copies -> short-circuit without calling scan.
        let skipped = t.submission_names(1, Mode::On, |_| {
            panic!("unlimited budget with no evictions/covered copies must skip frame_names scan")
        });
        assert!(skipped.is_empty());

        // Setting a finite budget re-enables frame_names scanning and pinning.
        t.set_texture_budget(1);
        let mut scanned = false;
        let pinned = t.submission_names(1, Mode::On, |_| {
            scanned = true;
            [old].into_iter().collect()
        });
        assert!(scanned, "finite budget must invoke frame_names scan");
        assert!(pinned.contains(&old));
        t.finish_submission_names(pinned);

        // Even with unlimited budget again, an unprotected covered copy must still invoke scan.
        t.set_texture_budget(0);
        f.place(0x800, 16);
        let mut covered_scanned = false;
        let covered_pinned = f.title.submission_names(2, Mode::On, |_| {
            covered_scanned = true;
            [old].into_iter().collect()
        });
        assert!(covered_scanned, "unprotected covered copy must invoke frame_names scan");
        assert!(covered_pinned.contains(&old));
        f.title.finish_submission_names(covered_pinned);
        drop(heap);
    }
}
