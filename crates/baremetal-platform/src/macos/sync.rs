//! macOS implementation of `sync`: mutex and condition variable objects,
//! and `os_sync` (macOS 14.4 and later) for wait-on-address.

use std::io;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// `BAREMETAL_JOB_FIX`: fair auto-reset wakes (counting) + yield to waiters after SetEvent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum JobFix {
    Off,
    On,
    Check,
}

#[cfg(test)]
static TEST_JOB_FIX: AtomicU32 = AtomicU32::new(0); // 0=env, 1=off, 2=on, 3=check

fn job_fix() -> JobFix {
    #[cfg(test)]
    {
        match TEST_JOB_FIX.load(Ordering::Relaxed) {
            1 => return JobFix::Off,
            2 => return JobFix::On,
            3 => return JobFix::Check,
            _ => {}
        }
    }
    static M: OnceLock<JobFix> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("BAREMETAL_JOB_FIX").ok().as_deref() {
        None | Some("" | "0" | "off") => JobFix::Off,
        Some("check") => JobFix::Check,
        Some(_) => JobFix::On,
    })
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits on `cv` until `ready` takes its turn (it consumes what it waits for).
fn wait_until<T>(
    mutex: &Mutex<T>,
    cv: &Condvar,
    timeout: Option<Duration>,
    mut ready: impl FnMut(&mut T) -> bool,
) -> bool {
    let deadline = timeout.map(|t| Instant::now() + t);
    let mut state = lock(mutex);
    loop {
        if ready(&mut state) {
            return true;
        }
        state = match deadline {
            None => cv.wait(state).unwrap_or_else(|e| e.into_inner()),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                cv.wait_timeout(state, left)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
        };
    }
}

/// A Win32-style event: signalled or not, manual or auto reset.
/// `signalled` is the lock-free try path; `gate` serialises waiters with `cv`.
/// With `BAREMETAL_JOB_FIX`, auto-reset uses `pending` wake credits (no coalesce) and
/// yields after `set` when waiters are parked so helpers claim before the setter steals.
#[derive(Debug)]
pub struct Event {
    manual: bool,
    signalled: AtomicBool,
    pending: AtomicU32,
    waiters: AtomicU32,
    gate: Mutex<()>,
    cv: Condvar,
}

impl Event {
    pub fn new(manual_reset: bool, initial: bool) -> io::Result<Event> {
        Ok(Event {
            manual: manual_reset,
            signalled: AtomicBool::new(initial),
            pending: AtomicU32::new(u32::from(initial && !manual_reset)),
            waiters: AtomicU32::new(0),
            gate: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    pub fn is_manual(&self) -> bool {
        self.manual
    }

    /// Lock-free peek used by diagnostics (`BAREMETAL_TRACE_JOBGATE`); not a take.
    pub fn is_signalled(&self) -> bool {
        if self.manual {
            return self.signalled.load(Ordering::Acquire);
        }
        if job_fix() != JobFix::Off {
            return self.pending.load(Ordering::Acquire) > 0;
        }
        self.signalled.load(Ordering::Acquire)
    }

    fn take_auto_legacy(&self) -> bool {
        self.signalled
            .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn take_auto_fix(&self) -> bool {
        loop {
            let p = self.pending.load(Ordering::Acquire);
            if p == 0 {
                return false;
            }
            if self
                .pending
                .compare_exchange(p, p - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if p == 1 {
                    self.signalled.store(false, Ordering::Release);
                }
                return true;
            }
        }
    }

    /// Lock-free take when already signalled (or observe a clear timeout=0 miss).
    pub fn try_wait(&self) -> bool {
        if self.manual {
            return self.signalled.load(Ordering::Acquire);
        }
        if job_fix() == JobFix::Off {
            self.take_auto_legacy()
        } else {
            self.take_auto_fix()
        }
    }

    /// Signals the event. A manual-reset event releases every waiter and
    /// stays set; an auto-reset one releases one and resets (or, with JOB_FIX,
    /// credits one pending wake without coalescing).
    pub fn set(&self) {
        if self.manual {
            self.signalled.store(true, Ordering::Release);
            let _g = lock(&self.gate);
            self.cv.notify_all();
            return;
        }
        let fix = job_fix();
        let had_waiters = self.waiters.load(Ordering::Acquire) > 0;
        if fix == JobFix::Off {
            self.signalled.store(true, Ordering::Release);
            let _g = lock(&self.gate);
            self.cv.notify_one();
            return;
        }
        let _ = fix; // Check and On share the counting path.
        self.pending.fetch_add(1, Ordering::Release);
        self.signalled.store(true, Ordering::Release);
        {
            let _g = lock(&self.gate);
            self.cv.notify_one();
        }
        // Let a parked helper run before this thread continues guest job self-service.
        if had_waiters {
            std::thread::yield_now();
        }
    }

    pub fn reset(&self) {
        self.signalled.store(false, Ordering::Release);
        if job_fix() != JobFix::Off {
            self.pending.store(0, Ordering::Release);
        }
    }

    /// Waits until signalled; `false` if `timeout` passes first.
    pub fn wait(&self, timeout: Option<Duration>) -> bool {
        if timeout == Some(Duration::ZERO) {
            return self.try_wait();
        }
        if self.try_wait() {
            return true;
        }
        let fix = job_fix() != JobFix::Off && !self.manual;
        if fix {
            self.waiters.fetch_add(1, Ordering::AcqRel);
        }
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut gate = lock(&self.gate);
        let got = loop {
            if self.try_wait() {
                break true;
            }
            gate = match deadline {
                None => self.cv.wait(gate).unwrap_or_else(|e| e.into_inner()),
                Some(deadline) => {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        break false;
                    };
                    self.cv
                        .wait_timeout(gate, left)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
            };
        };
        if fix {
            self.waiters.fetch_sub(1, Ordering::AcqRel);
        }
        got
    }
}

/// A counting semaphore with a maximum, as `CreateSemaphore` makes.
#[derive(Debug)]
pub struct Semaphore {
    max: u32,
    count: Mutex<u32>,
    cv: Condvar,
}

impl Semaphore {
    pub fn new(initial: u32, max: u32) -> io::Result<Semaphore> {
        if max == 0 || initial > max {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        Ok(Semaphore {
            max,
            count: Mutex::new(initial),
            cv: Condvar::new(),
        })
    }

    /// Adds `n` to the count and returns the count before; `None` (and no
    /// change) if that would pass the maximum.
    pub fn release(&self, n: u32) -> Option<u32> {
        let mut count = lock(&self.count);
        let before = *count;
        if n > self.max - before {
            return None;
        }
        *count += n;
        drop(count);
        match n {
            0 => {}
            1 => self.cv.notify_one(),
            _ => self.cv.notify_all(),
        }
        Some(before)
    }

    /// Takes one from the count, waiting for it; `false` on timeout.
    pub fn wait(&self, timeout: Option<Duration>) -> bool {
        wait_until(&self.count, &self.cv, timeout, |count| {
            let some = *count > 0;
            if some {
                *count -= 1;
            }
            some
        })
    }
}

const OS_CLOCK_MACH_ABSOLUTE_TIME: u32 = 32;

unsafe extern "C" {
    fn os_sync_wait_on_address(addr: *mut u32, value: u64, size: usize, flags: u32) -> i32;
    fn os_sync_wait_on_address_with_timeout(
        addr: *mut u32,
        value: u64,
        size: usize,
        flags: u32,
        clock: u32,
        timeout_ns: u64,
    ) -> i32;
    fn os_sync_wake_by_address_any(addr: *mut u32, size: usize, flags: u32) -> i32;
    fn os_sync_wake_by_address_all(addr: *mut u32, size: usize, flags: u32) -> i32;
}

/// Blocks while `*addr == expected` (`WaitOnAddress`). Returns at once if it
/// differs; `false` if `timeout` passes first. Spurious wake-ups are
/// possible: the caller re-checks.
pub fn wait_on_address(addr: &AtomicU32, expected: u32, timeout: Option<Duration>) -> bool {
    if let Some(t) = timeout
        && t.is_zero()
    {
        return addr.load(Ordering::Acquire) != expected;
    }
    let deadline = timeout.map(|t| Instant::now() + t);
    let p = addr.as_ptr();
    loop {
        // SAFETY: `p` is a live 4-byte aligned atomic.
        let r = unsafe {
            match deadline {
                None => os_sync_wait_on_address(p, u64::from(expected), 4, 0),
                Some(d) => {
                    let Some(left) = d.checked_duration_since(Instant::now()) else {
                        return addr.load(Ordering::Acquire) != expected;
                    };
                    if left.is_zero() {
                        return addr.load(Ordering::Acquire) != expected;
                    }
                    os_sync_wait_on_address_with_timeout(
                        p,
                        u64::from(expected),
                        4,
                        0,
                        OS_CLOCK_MACH_ABSOLUTE_TIME,
                        left.as_nanos().min(u128::from(u64::MAX)) as u64,
                    )
                }
            }
        };
        if r >= 0 {
            return true;
        }
        match io::Error::last_os_error().raw_os_error() {
            Some(4) => {}             // EINTR: retry with remaining time
            Some(60) => return false, // ETIMEDOUT
            _ => return true,         // EFAULT and the like: let the caller look
        }
    }
}

/// Wakes one thread blocked in [`wait_on_address`] on `addr`.
pub fn wake_one(addr: &AtomicU32) {
    // SAFETY: `addr` is a live 4-byte aligned atomic.
    unsafe { os_sync_wake_by_address_any(addr.as_ptr(), 4, 0) };
}

/// Wakes every thread blocked in [`wait_on_address`] on `addr`.
pub fn wake_all(addr: &AtomicU32) {
    // SAFETY: as above.
    unsafe { os_sync_wake_by_address_all(addr.as_ptr(), 4, 0) };
}

#[cfg(test)]
mod tests {
    use super::{Event, Semaphore, TEST_JOB_FIX};
    use std::sync::atomic::Ordering;
    use std::sync::{Barrier, mpsc};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn job_fix_counting_auto_reset_keeps_each_set_as_a_wake() {
        TEST_JOB_FIX.store(1, Ordering::Relaxed);
        let legacy = Event::new(false, false).unwrap();
        legacy.set();
        legacy.set();
        assert!(legacy.try_wait());
        assert!(!legacy.try_wait(), "legacy auto-reset coalesces");

        TEST_JOB_FIX.store(2, Ordering::Relaxed);
        let fixed = Event::new(false, false).unwrap();
        fixed.set();
        fixed.set();
        assert!(fixed.try_wait());
        assert!(fixed.try_wait(), "JOB_FIX keeps a wake credit per SetEvent");
        assert!(!fixed.try_wait());
        TEST_JOB_FIX.store(0, Ordering::Relaxed);
    }

    #[test]
    fn semaphore_can_release_the_maximum_count_promptly() {
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let semaphore = Semaphore::new(0, u32::MAX).unwrap();
            let previous = semaphore.release(u32::MAX);
            tx.send((previous, semaphore.release(0))).unwrap();
        });

        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2))
                .expect("bulk release timed out"),
            (Some(0), Some(u32::MAX))
        );
        worker.join().unwrap();
    }

    #[test]
    fn semaphore_waiters_can_only_take_released_permits() {
        let semaphore = Semaphore::new(0, 2).unwrap();
        let ready = Barrier::new(4);
        let (tx, rx) = mpsc::channel();
        thread::scope(|scope| {
            for _ in 0..3 {
                let (semaphore, ready, tx) = (&semaphore, &ready, tx.clone());
                scope.spawn(move || {
                    ready.wait();
                    tx.send(semaphore.wait(Some(Duration::from_secs(5))))
                        .unwrap();
                });
            }
            ready.wait();
            // Give the workers a chance to enter the condition variable wait.
            thread::sleep(Duration::from_millis(20));

            assert_eq!(semaphore.release(0), Some(0));
            assert!(!semaphore.wait(Some(Duration::ZERO)));
            assert_eq!(semaphore.release(2), Some(0));
            for _ in 0..2 {
                assert!(rx.recv_timeout(Duration::from_secs(1)).unwrap());
            }
            assert_eq!(semaphore.release(1), Some(0));
            assert!(rx.recv_timeout(Duration::from_secs(1)).unwrap());
            assert!(!semaphore.wait(Some(Duration::ZERO)));
        });
    }
}
