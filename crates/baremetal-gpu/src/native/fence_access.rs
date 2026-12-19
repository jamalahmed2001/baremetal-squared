//! Native handle lookup and CPU fence access shared with the title scheduler.

use baremetal_backend::backend::ComputeBackend;

pub(super) struct Factories<B: super::host::DescriptorBackend> {
    pub(super) queue: fn(&B, usize) -> Result<B::Queue, String>,
    pub(super) fence: fn(&B, usize, u64) -> Result<B::Fence, String>,
    pub(super) pause: fn(),
    pub(super) hw_rt_drain: fn(&super::host::NativeHost<B>, Option<&B::Queue>, &[u64]),
}

impl<B: super::host::DescriptorBackend> Default for Factories<B> {
    fn default() -> Self {
        Self {
            queue: |b, _| b.create_queue(),
            fence: |b, _, initial| b.create_fence(initial),
            pause: || {},
            hw_rt_drain: |_, _, _| {},
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) use metal::*;

#[cfg(target_os = "macos")]
mod metal {
    use super::Factories;
    use crate::native::glue::MetalTitle;
    use crate::object::This;
    use baremetal_core::fast_hash::{HashMap, HashSet};
    use baremetal_metal::frame_time::{self, Metric};
    use baremetal_metal::metal::{Fence, Queue, SyncDevice};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, MutexGuard, OnceLock};

    static ACCESS: OnceLock<Access> = OnceLock::new();
    // Written under the fence registry lock before anything under TITLE may change the summary.
    static CHANGING: AtomicBool = AtomicBool::new(false);
    #[cfg(test)]
    pub(in crate::native) static TEST_ON: AtomicBool = AtomicBool::new(false);

    pub(in crate::native) type Blocker = Box<dyn FnOnce(u64) -> bool>;

    #[derive(Default)]
    pub(in crate::native) struct FenceState {
        handles: HashMap<usize, Fence>,
        pub(in crate::native) pump_needed: bool,
        pub(in crate::native) copy_back: bool,
        pub(in crate::native) unmade: bool,
        pub(in crate::native) lower: HashSet<usize>,
    }

    impl FenceState {
        fn allows(&self, key: usize, signal: bool) -> bool {
            let blocked = if signal {
                self.lower.contains(&key)
            } else {
                self.copy_back
            };
            !self.pump_needed && !self.unmade && !blocked
        }

        fn allows_sync_all(&self) -> bool {
            !self.pump_needed && !self.unmade && !self.copy_back
        }
    }

    struct Access {
        device: SyncDevice,
        fences: Mutex<FenceState>,
        // Some(queue) is ready to transfer to Title, None means Title already owns the queue.
        queues: Mutex<HashMap<usize, Option<Queue>>>,
    }

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn access() -> &'static Access {
        ACCESS
            .get()
            .expect("shared device installed before the factories")
    }

    pub(in crate::native) fn enabled() -> bool {
        #[cfg(test)]
        if TEST_ON.load(Ordering::Relaxed) {
            return true;
        }
        super::super::fence_offlock()
    }

    pub(in crate::native) fn install(title: &mut MetalTitle) {
        if enabled() || cfg!(test) {
            ACCESS.get_or_init(|| Access {
                device: title.host.backend.shared_sync_device(),
                fences: Mutex::default(),
                queues: Mutex::default(),
            });
            title.handles = Factories {
                queue: |_, key| access().make_queue(key),
                fence: |_, key, initial| access().make_fence(key, initial),
                pause: || {
                    if !CHANGING.load(Ordering::Relaxed) {
                        let _fences = lock(&access().fences);
                        CHANGING.store(true, Ordering::Release);
                    }
                },
                hw_rt_drain: title.handles.hw_rt_drain,
            };
        }
    }

    pub(in crate::native) fn publish(f: impl FnOnce(&mut FenceState)) {
        if CHANGING.load(Ordering::Relaxed) {
            let mut fences = lock(&access().fences);
            f(&mut fences);
            CHANGING.store(false, Ordering::Release);
        }
    }

    pub(in crate::native) fn forget_fence(key: usize) {
        if let Some(access) = ACCESS.get() {
            lock(&access.fences).handles.remove(&key);
        }
    }

    pub(in crate::native) fn forget_queue(key: usize) {
        if let Some(access) = ACCESS.get() {
            lock(&access.queues).remove(&key);
        }
    }

    pub(in crate::native) fn prepare_queue(key: usize) {
        if enabled()
            && let Some(access) = ACCESS.get()
        {
            let mut queues = lock(&access.queues);
            if let std::collections::hash_map::Entry::Vacant(slot) = queues.entry(key)
                && let Ok(queue) = access.device.create_queue()
            {
                slot.insert(Some(queue));
            }
        }
    }

    impl Access {
        fn make_queue(&self, key: usize) -> Result<Queue, String> {
            let mut queues = lock(&self.queues);
            if let Some(queue) = queues.get_mut(&key).and_then(Option::take) {
                return Ok(queue);
            }
            let queue = self.device.create_queue()?;
            queues.insert(key, None);
            Ok(queue)
        }

        fn make_fence(&self, key: usize, initial: u64) -> Result<Fence, String> {
            let mut fences = lock(&self.fences);
            self.lookup_fence(&mut fences, key, initial).cloned()
        }

        fn lookup_fence<'a>(
            &self,
            fences: &'a mut FenceState,
            key: usize,
            initial: u64,
        ) -> Result<&'a Fence, String> {
            use std::collections::hash_map::Entry;
            match fences.handles.entry(key) {
                Entry::Occupied(e) => Ok(e.into_mut()),
                Entry::Vacant(e) => Ok(e.insert(self.device.create_fence(initial)?)),
            }
        }
    }

    fn with_fence<R>(
        key: This,
        signal: bool,
        run: impl FnOnce(&SyncDevice, &Fence) -> R,
    ) -> Option<R> {
        if !enabled() || CHANGING.load(Ordering::Acquire) {
            return None;
        }
        let access = ACCESS.get()?;
        let mut fences = lock(&access.fences);
        let id = key as usize;
        if CHANGING.load(Ordering::Relaxed) || !fences.allows(id, signal) {
            return None;
        }
        let fence = access
            .lookup_fence(&mut fences, id, crate::fence::initial(key))
            .ok()?;
        let result = run(&access.device, fence);
        frame_time::count(Metric::FenceOfflockHits, 1);
        Some(result)
    }

    pub(in crate::native) fn read(key: This, wait: Option<u64>) -> Option<(u64, Option<Blocker>)> {
        with_fence(key, false, |device, fence| {
            let done = device.completed(fence);
            crate::fence::sync_host(key, done);
            let blocker = wait
                .filter(|&want| want > done)
                .and_then(|want| device.blocker(fence, want));
            (done, blocker)
        })
    }

    pub(in crate::native) fn signal(key: This, value: u64) -> Option<()> {
        with_fence(key, true, |device, fence| {
            device.signal(fence, value);
            crate::fence::set(key, value);
        })
    }

    /// Publishes all known fences' completed Metal event values without taking `TITLE` when
    /// no pump, unmade fence, or copy-back is pending.
    pub(in crate::native) fn sync_all_completed() -> bool {
        if !enabled() || CHANGING.load(Ordering::Acquire) {
            return false;
        }
        let Some(access) = ACCESS.get() else {
            return false;
        };
        let fences = lock(&access.fences);
        if CHANGING.load(Ordering::Relaxed) || !fences.allows_sync_all() {
            return false;
        }
        for (&key, fence) in &fences.handles {
            let done = access.device.completed(fence);
            crate::fence::sync_host(key as This, done);
        }
        frame_time::count(Metric::FenceOfflockHits, 1);
        true
    }

    #[cfg(test)]
    #[test]
    fn fence_obligations_gate_reads_and_signals() {
        let mut state = FenceState::default();
        assert!(state.allows(1, false) && state.allows(1, true) && state.allows_sync_all());

        state.copy_back = true;
        assert!(!state.allows(1, false) && !state.allows_sync_all());
        assert!(state.allows(1, true));
        state.copy_back = false;

        state.lower.insert(1);
        assert!(!state.allows(1, true));
        assert!(state.allows(1, false) && state.allows(2, true) && state.allows_sync_all());

        state.pump_needed = true;
        assert!(!state.allows(2, false) && !state.allows(2, true) && !state.allows_sync_all());
        state.pump_needed = false;
        state.unmade = true;
        assert!(!state.allows(2, false) && !state.allows(2, true) && !state.allows_sync_all());
    }
}
