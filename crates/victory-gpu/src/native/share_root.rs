//! `VICTORY_SHARE_ROOT`: share unchanged Cmd root Vecs via Rc (`=1`/`=check`, off by default).

use std::cell::Cell;
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_backend::resources::GraphicsBackend;

use super::list::Root;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
}

pub(crate) fn mode() -> Mode {
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_SHARE_ROOT").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::On,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_SHARE_ROOT: reuse Rc root snapshots across unchanged draws/dispatches"
            );
        }
        m
    })
}

#[allow(dead_code)]
pub(crate) fn on() -> bool {
    matches!(mode(), Mode::On)
}

#[allow(dead_code)]
pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

#[allow(dead_code)]
pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    let prev = OVERRIDE.replace(Some(m));
    let r = f();
    OVERRIDE.set(prev);
    r
}

static SHARED: AtomicU64 = AtomicU64::new(0);
static REBUILT: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_shared() {
    SHARED.fetch_add(1, Relaxed);
}

pub(crate) fn note_rebuilt() {
    REBUILT.fetch_add(1, Relaxed);
}

pub(crate) fn note_compared() {
    COMPARED.fetch_add(1, Relaxed);
}

pub(crate) fn note_difference() {
    DIFFERENCES.fetch_add(1, Relaxed);
}

pub(crate) fn shared() -> u64 {
    SHARED.load(Relaxed)
}

pub(crate) fn rebuilt() -> u64 {
    REBUILT.load(Relaxed)
}

pub(crate) fn compared() -> u64 {
    COMPARED.load(Relaxed)
}

pub(crate) fn differences() -> u64 {
    DIFFERENCES.load(Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_counters() {
    SHARED.store(0, Relaxed);
    REBUILT.store(0, Relaxed);
    COMPARED.store(0, Relaxed);
    DIFFERENCES.store(0, Relaxed);
}

/// Content equality for root slots (tables by `Rc::ptr_eq`).
pub(crate) fn roots_eq<B: GraphicsBackend>(a: &[Option<Root<B>>], b: &[Option<Root<B>>]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).all(|(a, b)| match (a, b) {
        (None, None) => true,
        (Some(Root::View(x)), Some(Root::View(y))) => x == y,
        (Some(Root::Constants(x)), Some(Root::Constants(y))) => x == y,
        (Some(Root::Table(h, i)), Some(Root::Table(g, j))) => Rc::ptr_eq(h, g) && i == j,
        (Some(Root::PendingTable(x)), Some(Root::PendingTable(y))) => x == y,
        _ => false,
    })
}

/// Snapshot `state` into an `Rc`, sharing across unchanged roots when the flag is on.
pub(crate) fn snap<B: GraphicsBackend>(
    state: &[Option<Root<B>>],
    cache: &mut Option<Rc<Vec<Option<Root<B>>>>>,
) -> Rc<Vec<Option<Root<B>>>> {
    match mode() {
        Mode::Off => {
            note_rebuilt();
            Rc::new(state.to_vec())
        }
        Mode::On => {
            if let Some(shared) = cache.as_ref() {
                note_shared();
                return shared.clone();
            }
            note_rebuilt();
            let owned = Rc::new(state.to_vec());
            *cache = Some(owned.clone());
            owned
        }
        Mode::Check => {
            let owned = Rc::new(state.to_vec());
            let shared = cache.get_or_insert_with(|| Rc::new(state.to_vec())).clone();
            note_compared();
            if !roots_eq(owned.as_slice(), shared.as_slice()) {
                note_difference();
                // Fail closed: keep the fresh owned clone.
                note_rebuilt();
                return owned;
            }
            note_shared();
            shared
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_parses_as_off() {
        let parsed = match Option::<&str>::None {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::On,
        };
        assert_eq!(parsed, Mode::Off);
        assert_eq!(
            match Some("check") {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some(_) => Mode::On,
            },
            Mode::Check
        );
        assert_eq!(
            match Some("1") {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some(_) => Mode::On,
            },
            Mode::On
        );
    }

    #[test]
    fn check_mode_is_wanted_not_on_only() {
        assert_ne!(Mode::Check, Mode::On);
        assert_ne!(Mode::Check, Mode::Off);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod list_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{Cmd, ComputePso, NativeList, Root};
    use std::rc::Rc;
    use std::sync::Mutex;

    // Global counters are process-wide; serialize so counts stay meaningful.
    static LOCK: Mutex<()> = Mutex::new(());

    fn dispatch_twice() -> NativeList<Recording> {
        let mut list = NativeList::<Recording>::default();
        let pipeline = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: None,
        });
        list.set_compute_pipeline(&pipeline);
        list.set_compute_root_view(0, 0x1000);
        list.dispatch(1, 1, 1).unwrap();
        list.dispatch(1, 1, 1).unwrap();
        list
    }

    #[test]
    fn on_shares_unchanged_root_across_dispatches() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let list = with_mode(Mode::On, || {
            reset_counters();
            dispatch_twice()
        });
        let Cmd::Dispatch { root: a, .. } = &list.cmds[0] else {
            panic!("expected dispatch");
        };
        let Cmd::Dispatch { root: b, .. } = &list.cmds[1] else {
            panic!("expected dispatch");
        };
        assert!(Rc::ptr_eq(a, b), "unchanged root must share one Rc");
        assert_eq!(shared(), 1, "second dispatch reuses");
        assert_eq!(rebuilt(), 1, "first dispatch builds");
        assert_eq!(differences(), 0);
    }

    #[test]
    fn on_rebuilds_after_root_mutate() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        with_mode(Mode::On, || {
            reset_counters();
            let mut list = NativeList::<Recording>::default();
            let pipeline = Rc::new(ComputePso {
                pso: (),
                threads: [1; 3],
                binding: None,
            });
            list.set_compute_pipeline(&pipeline);
            list.set_compute_root_view(0, 0x1000);
            list.dispatch(1, 1, 1).unwrap();
            list.set_compute_root_view(0, 0x2000);
            list.dispatch(1, 1, 1).unwrap();
            let Cmd::Dispatch { root: a, .. } = &list.cmds[0] else {
                panic!("expected dispatch");
            };
            let Cmd::Dispatch { root: b, .. } = &list.cmds[1] else {
                panic!("expected dispatch");
            };
            assert!(!Rc::ptr_eq(a, b));
            assert!(matches!(a[0], Some(Root::View(0x1000))));
            assert!(matches!(b[0], Some(Root::View(0x2000))));
            assert_eq!(rebuilt(), 2);
            assert_eq!(shared(), 0);
        });
    }

    #[test]
    fn check_agrees_and_shares() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let list = with_mode(Mode::Check, || {
            reset_counters();
            dispatch_twice()
        });
        let Cmd::Dispatch { root: a, .. } = &list.cmds[0] else {
            panic!("expected dispatch");
        };
        let Cmd::Dispatch { root: b, .. } = &list.cmds[1] else {
            panic!("expected dispatch");
        };
        assert!(Rc::ptr_eq(a, b));
        assert_eq!(compared(), 2);
        assert_eq!(differences(), 0);
        assert_eq!(shared(), 2);
    }

    #[test]
    fn check_fails_closed_on_stale_cache() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        with_mode(Mode::Check, || {
            reset_counters();
            let mut cache = Some(Rc::new(vec![Some(Root::<Recording>::View(0xdead))]));
            let state = vec![Some(Root::<Recording>::View(0x1000))];
            let got = snap(&state, &mut cache);
            assert!(matches!(got[0], Some(Root::View(0x1000))));
            assert_eq!(differences(), 1);
            assert!(!Rc::ptr_eq(&got, cache.as_ref().unwrap()));
        });
    }

    #[test]
    fn off_does_not_share() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let list = with_mode(Mode::Off, || {
            reset_counters();
            dispatch_twice()
        });
        let Cmd::Dispatch { root: a, .. } = &list.cmds[0] else {
            panic!("expected dispatch");
        };
        let Cmd::Dispatch { root: b, .. } = &list.cmds[1] else {
            panic!("expected dispatch");
        };
        assert!(!Rc::ptr_eq(a, b));
        assert_eq!(rebuilt(), 2);
        assert_eq!(shared(), 0);
    }
}
