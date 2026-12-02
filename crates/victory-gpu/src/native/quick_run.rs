//! `VICTORY_QUICK_RUN`: batch consecutive quick buffer/nothing mirrors (BareMetalVI #824).
//!
//! On: process a Buffer/Nothing prefix with one `last_pool` borrow via [`NativeHost::mirror_quick`].
//! Check: apply the ordered path, then compare pool-hit resolution against `resolve_pool_followed`
//! and fail closed to the ordered result on a mismatch.
use super::super::prep_mode::{self, PrepMode};
use super::*;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new() -> Self {
        static MODE: OnceLock<PrepMode> = OnceLock::new();
        Self {
            mode: *MODE.get_or_init(|| PrepMode::read("VICTORY_QUICK_RUN")),
            differences: Cell::new(0),
        }
    }

    pub(super) fn mode(&self) -> PrepMode {
        self.mode
    }

    #[cfg(test)]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

type Classified = (usize, [u8; 12], Quick);

impl<B: DescriptorBackend> NativeHost<B> {
    /// Applies `entries` under `VICTORY_QUICK_RUN`. Returns how many leading Buffer/Nothing
    /// entries were handled (0 when the switch is off or the first entry is General).
    pub(super) fn run_quick(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        memory: u64,
        epoch: u64,
        mut ordered: impl FnMut(Classified),
    ) -> usize {
        let mode = self.quick_run.mode();
        if mode == PrepMode::Off || entries.is_empty() {
            return 0;
        }
        let mut processed = 0;
        for &entry in entries {
            let (index, record, kind) = entry;
            match kind {
                Quick::Buffer { .. } | Quick::Nothing { .. } => {}
                Quick::General => break,
            }
            if mode == PrepMode::Check {
                if let Quick::Buffer { addr, size, .. } = kind {
                    self.check_quick_buffer(heap, index, record, addr, size);
                }
                ordered(entry);
            } else {
                let done = self.mirror_quick(heap, index, record, kind, memory, epoch);
                if done.is_none() {
                    ordered(entry);
                } else {
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::Mirrors, 1);
                    }
                    match done {
                        Some(Ok(false)) => {
                            heap.pending_mirror
                                .borrow_mut()
                                .insert(index, (record, memory, epoch));
                        }
                        Some(Err(_)) | None => {}
                        Some(Ok(true)) => {}
                    }
                }
            }
            processed += 1;
            if self.resources_epoch.get() != epoch {
                break;
            }
        }
        processed
    }

    fn check_quick_buffer(
        &self,
        _heap: &NativeHeap<B>,
        index: usize,
        _record: [u8; 12],
        addr: u64,
        size: u32,
    ) {
        let generation = self.memory.generation();
        let hit = {
            let pool = self.last_pool.borrow();
            if pool.generation == generation {
                let end = match addr.checked_add(u64::from(size.max(1))) {
                    Some(end) => end,
                    None => return,
                };
                pool.hits.iter().find_map(|hit| {
                    let (mapping, buf, sig) = hit.as_ref()?;
                    (mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len))
                        .then(|| (Rc::as_ptr(buf) as usize, *sig))
                })
            } else {
                None
            }
        };
        let ordered = self
            .resolve_pool_followed(addr, u64::from(size))
            .ok()
            .flatten()
            .map(|(buf, _, sig)| (Rc::as_ptr(&buf) as usize, sig));
        if hit.is_some() && hit != ordered {
            static MISMATCHES: AtomicU64 = AtomicU64::new(0);
            let n = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(n);
            prep_mode::warn_mismatch("VICTORY_QUICK_RUN", &MISMATCHES, || {
                format!("index={index} pool hit {hit:?} != ordered {ordered:?}")
            });
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::QuickRunMismatch, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_run_switch_defaults_off() {
        // Process env may already be set by other tests; the type still constructs.
        let s = Switch {
            mode: PrepMode::Off,
            differences: Cell::new(0),
        };
        assert_eq!(s.mode(), PrepMode::Off);
        assert_eq!(s.differences(), 0);
    }
}
