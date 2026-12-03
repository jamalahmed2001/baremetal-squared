//! Two frame slots shared by recording, held queues, the Metal completion callback and copy-back.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Check,
    On,
}

/// Umbrella `FRAME_OVERLAP` or generation-only `FRAME_GENERATION_OVERLAP` → On/Check/Off.
pub fn mode_from_env(frame_overlap: Option<&str>, generation: Option<&str>) -> Mode {
    let values = [frame_overlap, generation];
    if values.iter().any(|v| *v == Some("1")) {
        Mode::On
    } else if values.iter().any(|v| *v == Some("check")) {
        Mode::Check
    } else {
        Mode::Off
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        mode_from_env(
            crate::switches::FRAME_OVERLAP.var().ok().as_deref(),
            crate::switches::FRAME_GENERATION_OVERLAP.var().ok().as_deref(),
        )
    })
}

#[derive(Default)]
struct Resources {
    sealed: AtomicBool,
    gpu_pending: AtomicUsize,
    present_keys: Mutex<Vec<usize>>,
}

/// A queued packet or an owed copy-back keeps a lease until its own work is finished.
#[derive(Clone)]
pub struct Lease(Arc<Resources>);

impl Lease {
    pub fn seal(&self) {
        self.0.sealed.store(true, Ordering::Release);
    }

    pub fn with_present_keys<R>(
        &self,
        keys: impl IntoIterator<Item = usize>,
        f: impl FnOnce(&[usize]) -> R,
    ) -> R {
        let mut scratch = self
            .0
            .present_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        scratch.clear();
        scratch.extend(keys);
        f(&scratch)
    }
}

#[derive(Default)]
struct Slot {
    token: Option<u64>,
    resources: Arc<Resources>,
}

#[derive(Default)]
struct Ring {
    slots: [Slot; 2],
}

impl Ring {
    fn reap(&mut self) -> u64 {
        let mut retired = 0;
        while let Some(slot) = self
            .slots
            .iter_mut()
            .filter(|s| s.token.is_some())
            .min_by_key(|s| s.token)
        {
            let resources = &slot.resources;
            if Arc::strong_count(resources) != 1
                || resources.gpu_pending.load(Ordering::Acquire) != 0
                || !resources.sealed.load(Ordering::Acquire)
            {
                break;
            }
            slot.token = None;
            retired += 1;
        }
        retired
    }

    fn admit(&mut self, token: u64) -> Option<u64> {
        let lead = self.slots.iter().filter(|s| s.token.is_some()).count();
        let slot = self.slots.iter_mut().find(|s| s.token.is_none())?;
        slot.resources.sealed.store(false, Ordering::Relaxed);
        slot.token = Some(token);
        Some(lead as u64)
    }

    fn lease(&self, token: u64) -> Option<Lease> {
        self.slots
            .iter()
            .find(|s| s.token == Some(token))
            .map(|s| Lease(s.resources.clone()))
    }
}

static RING: LazyLock<Mutex<Ring>> = LazyLock::new(Default::default);
#[cfg(test)]
static PACING_BLOCKED: AtomicBool = AtomicBool::new(false);

fn ring() -> std::sync::MutexGuard<'static, Ring> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
pub struct Admission {
    pub lead: Option<u64>,
    pub retired: u64,
    pub full: bool,
}

/// Wait outside host locks. Check mode observes saturation without changing the title's pace.
pub fn admit(token: u64) -> Admission {
    let mode = mode();
    let mut result = Admission::default();
    if mode == Mode::Off {
        return result;
    }
    loop {
        let mut ring = ring();
        result.retired += ring.reap();
        result.lead = ring.admit(token);
        if result.lead.is_some() {
            return result;
        }
        result.full = true;
        if mode == Mode::Check {
            return result;
        }
        #[cfg(test)]
        PACING_BLOCKED.store(true, Ordering::Release);
        drop(ring);
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub fn present_lease(token: u64) -> Option<Lease> {
    (mode() != Mode::Off).then(|| ring().lease(token)).flatten()
}

/// Legacy submits have no token. Keep all live slots until the untagged work finishes.
pub fn submission_leases(token: u64) -> Vec<Lease> {
    if mode() == Mode::Off {
        return Vec::new();
    }
    let ring = ring();
    if let Some(lease) = ring.lease(token) {
        return vec![lease];
    }
    ring.slots
        .iter()
        .filter(|s| s.token.is_some())
        .map(|s| Lease(s.resources.clone()))
        .collect()
}

thread_local! {
    static ENCODING: RefCell<Vec<Lease>> = const { RefCell::new(Vec::new()) };
}

/// Capture the current submission before its work crosses to an encode thread.
pub fn capture_encoding_leases() -> Vec<Lease> {
    ENCODING.with_borrow(Clone::clone)
}

/// The caller keeps these leases on its packet until it reaches the encode thread.
pub fn encode<R>(mut leases: Vec<Lease>, f: impl FnOnce() -> R) -> R {
    if leases.is_empty() {
        return f();
    }
    struct Restore(Vec<Lease>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENCODING.replace(std::mem::take(&mut self.0));
        }
    }
    leases.sort_unstable_by_key(|lease| Arc::as_ptr(&lease.0));
    leases.dedup_by(|a, b| Arc::ptr_eq(&a.0, &b.0));
    let _restore = Restore(ENCODING.replace(leases));
    f()
}

/// An abandoned completion token leaves its GPU uses pending. CPU recovery cannot retire them.
pub struct Completion(Vec<Lease>);

impl Completion {
    pub fn for_commit() -> Option<Self> {
        let leases = capture_encoding_leases();
        for lease in &leases {
            lease.0.gpu_pending.fetch_add(1, Ordering::Relaxed);
        }
        (!leases.is_empty()).then_some(Self(leases))
    }

    pub fn completed(self) {
        for lease in self.0 {
            lease.0.gpu_pending.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_overlap_umbrella_and_generation_switch_agree() {
        assert_eq!(mode_from_env(None, None), Mode::Off);
        assert_eq!(mode_from_env(Some("0"), Some("off")), Mode::Off);
        assert_eq!(mode_from_env(Some("1"), None), Mode::On);
        assert_eq!(mode_from_env(None, Some("1")), Mode::On);
        assert_eq!(mode_from_env(Some("check"), None), Mode::Check);
        assert_eq!(mode_from_env(None, Some("check")), Mode::Check);
        assert_eq!(mode_from_env(Some("check"), Some("1")), Mode::On);
        assert_eq!(mode_from_env(Some("1"), Some("check")), Mode::On);
    }

    #[test]
    fn frame_overlap_off_skips_admission_and_leases() {
        if mode() != Mode::Off {
            return;
        }
        assert!(admit(9001).lead.is_none());
        assert!(!admit(9001).full);
        assert!(present_lease(9001).is_none());
        assert!(submission_leases(9001).is_empty());
        assert!(encode(Vec::new(), || Completion::for_commit()).is_none());
    }

    #[test]
    fn frame_overlap_waits_for_gpu_and_cpu_use_in_order() {
        let mut ring = Ring::default();
        assert_eq!(ring.admit(10), Some(0));
        let first = ring.lease(10).unwrap();
        let queued = first.clone();
        let copyback = first.clone();
        let scratch = first.with_present_keys([41], |keys| keys.as_ptr() as usize);
        first.seal();
        drop(first);
        assert_eq!(ring.admit(11), Some(1));
        ring.lease(11).unwrap().seal();
        assert_eq!(ring.reap(), 0, "held packet prevents retirement");
        assert_eq!(ring.admit(12), None);

        let (graphics, compute) = encode(vec![queued], || {
            (
                Completion::for_commit().unwrap(),
                Completion::for_commit().unwrap(),
            )
        });
        compute.completed();
        assert_eq!(ring.reap(), 0, "other queue still reads frame 10");
        graphics.completed();
        assert_eq!(ring.reap(), 0, "copy-back still holds frame 10");
        drop(copyback);
        assert_eq!(ring.reap(), 2);
        assert_eq!(ring.admit(12), Some(0));
        ring.lease(12).unwrap().with_present_keys([52], |keys| {
            assert_eq!(keys.as_ptr() as usize, scratch);
            assert_eq!(keys, [52]);
        });
        assert!(ring.lease(10).is_none());
    }

    #[test]
    fn frame_overlap_does_not_retire_after_a_lost_completion() {
        let mut ring = Ring::default();
        ring.admit(10);
        ring.admit(11);
        let first = ring.lease(10).unwrap();
        first.seal();
        // Losing the callback is not completion. There is no CPU path that can retire this slot.
        drop(encode(vec![first], || Completion::for_commit().unwrap()));
        ring.lease(11).unwrap().seal();
        assert_eq!(ring.reap(), 0);
        assert_eq!(ring.admit(12), None);
    }

    #[test]
    fn frame_overlap_waits_for_present_even_when_work_is_done() {
        let mut ring = Ring::default();
        ring.admit(10);
        let first = ring.lease(10).unwrap();
        encode(vec![first.clone()], || {
            Completion::for_commit().unwrap().completed()
        });
        drop(first);
        assert_eq!(ring.reap(), 0);
        ring.lease(10).unwrap().seal();
        assert_eq!(ring.reap(), 1);
    }
}

#[cfg(test)]
#[test]
fn frame_overlap_on_backpressures_the_third_origin() {
    use std::sync::mpsc;
    if mode() != Mode::On {
        return;
    }
    assert_eq!(admit(1).lead, Some(0));
    let first = present_lease(1).unwrap();
    first.seal();
    let completion = encode(vec![first], || Completion::for_commit().unwrap());
    assert_eq!(admit(2).lead, Some(1));
    let (tx, rx) = mpsc::sync_channel(0);
    let origin = std::thread::spawn(move || tx.send(admit(3)).unwrap());
    let until = std::time::Instant::now() + Duration::from_secs(3);
    while !PACING_BLOCKED.load(Ordering::Acquire) {
        assert!(
            std::time::Instant::now() < until,
            "third origin did not reach the gate"
        );
        std::thread::yield_now();
    }
    assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    completion.completed();
    let admitted = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(admitted.full);
    assert_eq!(admitted.lead, Some(1));
    origin.join().unwrap();
    println!("frame overlap: third origin waited for the first completion");
}
