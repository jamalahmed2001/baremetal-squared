//! `VICTORY_NATIVE_HOST_THREAD=1` (BareMetalVI #455): submissions, queue signals and queue waits
//! run on one host thread ("victory native submit"), in the order the title made them.
//! `ExecuteCommandLists` copies its lists' segments under `TITLE` and returns; the host thread
//! then runs the rest of the submission while the title's thread goes on. A present (unless
//! posted too, see [`host_present`]), a queue's release and a page remap first wait until every
//! posted job ran. Off by default.

use super::*;

/// Whether submissions are posted to the host thread (read once).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_NATIVE_HOST_THREAD");
        if on {
            tracing::info!("VICTORY_NATIVE_HOST_THREAD=1: submissions run on the host thread");
        }
        on
    })
}

/// A submission's segments, copied under `TITLE`.
pub(super) type Segments = Vec<(super::super::list::NativeList<Metal>, Vec<Wait>)>;

/// A value that only `TITLE`'s holder touches (the `Rc`s of copied segments), sent along with a
/// job that touches it only under `TITLE`.
pub(super) struct UnderTitle<T>(pub(super) T);
// SAFETY: the job is the only user, and it uses and drops the value under `TITLE`.
unsafe impl<T> Send for UnderTitle<T> {}

type HostJob = Box<dyn FnOnce() + Send>;

static PENDING: Mutex<usize> = Mutex::new(0);
static IDLE: std::sync::Condvar = std::sync::Condvar::new();

thread_local! {
    static ON_HOST_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn on_host_thread() -> bool {
    ON_HOST_THREAD.with(std::cell::Cell::get)
}

/// Runs `job` on the host thread after every job posted before it.
pub(super) fn post(job: impl FnOnce() + Send + 'static) {
    static SENDER: OnceLock<Mutex<std::sync::mpsc::Sender<HostJob>>> = OnceLock::new();
    let sender = SENDER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<HostJob>();
        std::thread::Builder::new()
            .name("victory native submit".into())
            .spawn(move || {
                ON_HOST_THREAD.with(|c| c.set(true));
                for job in rx {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
                        tracing::error!("a host-thread job panicked");
                    }
                    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    *pending -= 1;
                    if *pending == 0 {
                        IDLE.notify_all();
                    }
                }
            })
            .expect("host thread");
        Mutex::new(tx)
    });
    *PENDING.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    let _ = sender
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .send(Box::new(job));
}

/// Waits until every posted job has run; returns at once on the host thread itself or with
/// nothing posted. Never called with `TITLE` held: the jobs take it.
pub(crate) fn drain() {
    if on() {
        drain_posted();
    }
}

fn drain_posted() {
    if on_host_thread() {
        return;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    while *pending > 0 {
        pending = IDLE.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
}

/// `ExecuteCommandLists` with the host thread: the lists' segments are copied now (the title may
/// reset and record the lists again at once) and the submission is posted. False when the
/// caller must submit itself (no host GPU).
pub(super) fn post_submit(queue: This, lists: &[This]) -> bool {
    if on_host_thread() {
        return false;
    }
    // `VICTORY_NATIVE_LOCK_SPLIT`: every list split — copy ops under the list mutex and replay on
    // the host thread without the submitting thread taking TITLE.
    if let Some(ops) = split::all_ops(lists) {
        let queue = queue as usize;
        post(move || {
            let Some(copied) =
                with_title_kind(Metric::HoldSubmit, |t| UnderTitle(split::replay_all(t, &ops)))
            else {
                return;
            };
            submit_from(queue as This, &[], Some(copied));
        });
        return true;
    }
    let Some(copied) = with_title_kind(Metric::HoldSubmit, |t| UnderTitle(copy_segments(t, lists)))
    else {
        return false;
    };
    let queue = queue as usize;
    post(move || submit_from(queue as This, &[], Some(copied)));
    true
}

/// The segments of `lists`, in order, under `TITLE`.
pub(super) fn copy_segments(t: &mut MetalTitle, lists: &[This]) -> Segments {
    let mut segments = Vec::new();
    for &l in lists.iter().filter(|l| !l.is_null()) {
        let mut list = crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner());
        resolve_pending_roots(t, &mut list);
        segments.extend(list.segments(t));
    }
    segments
}

/// A queue signal or wait with the host thread: posted in order with the submissions. False
/// when the caller runs it now (the switch off, or on the host thread already).
pub(super) fn post_queue_op(op: impl FnOnce() + Send + 'static) -> bool {
    if !on() || on_host_thread() {
        return false;
    }
    post(op);
    true
}

/// `VICTORY_NATIVE_HOST_PRESENT=1` (with `VICTORY_NATIVE_HOST_THREAD=1`): `PresentX` is posted
/// to the host thread in order with the submissions instead of draining it.
fn host_present() -> bool {
    on() && crate::switch::on("VICTORY_NATIVE_HOST_PRESENT")
}

static PRESENTS_POSTED: Mutex<usize> = Mutex::new(0);
static PRESENT_RAN: std::sync::Condvar = std::sync::Condvar::new();

/// `PresentX` with [`host_present`]: waits until the previous posted present ran, then posts
/// this one. False when the caller presents itself (after draining the host thread).
pub(super) fn post_present(queue: This, planes: &[This]) -> bool {
    if !host_present() || on_host_thread() {
        return false;
    }
    {
        let mut posted = PRESENTS_POSTED.lock().unwrap_or_else(|e| e.into_inner());
        while *posted >= 1 {
            posted = PRESENT_RAN.wait(posted).unwrap_or_else(|e| e.into_inner());
        }
        *posted += 1;
    }
    let (queue, planes) = (
        queue as usize,
        planes.iter().map(|&p| p as usize).collect::<Vec<_>>(),
    );
    post(move || {
        struct Ran;
        impl Drop for Ran {
            fn drop(&mut self) {
                *PRESENTS_POSTED.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
                PRESENT_RAN.notify_all();
            }
        }
        let _ran = Ran;
        let planes: Vec<This> = planes.iter().map(|&p| p as This).collect();
        present(queue as This, &planes);
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posted_jobs_run_in_order_and_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..64 {
            let seen = seen.clone();
            post(move || {
                assert!(on_host_thread());
                seen.lock().unwrap().push(i);
            });
        }
        drain_posted();
        assert_eq!(*seen.lock().unwrap(), (0..64).collect::<Vec<_>>());
        assert!(!on_host_thread());
    }
}
