//! Try the raw write at its API call. A busy title lock, a live GPU reader, an older
//! deferred write, or an unproven slot leaves the existing queue in charge.
use super::*;
use crate::native::host::NativeHost;
use std::sync::atomic::AtomicU64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Check,
    On,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match baremetal_core::switches::RAW_HEAP_PUBLISH.var().as_deref() {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        },
    )
}

pub(super) fn checking() -> bool {
    mode() == Mode::Check || NativeHost::<Metal>::checks_raw_heap_generations()
}

pub(super) fn candidate(op: &DeferredOp) -> Option<(u64, [u8; 12])> {
    match *op {
        DeferredOp::Created {
            handle,
            record,
            realize: crate::descriptor::CreatedRealize::Nothing,
            in_heap: true,
        }
        | DeferredOp::Copied {
            handle,
            record,
            in_heap: true,
        } => Some((handle, record)),
        _ => None,
    }
}

pub(super) fn try_publish(ops: &[DeferredOp]) -> bool {
    if mode() != Mode::On
        || ops.len() > 128
        || DEFERRED_ANY.load(Ordering::Acquire)
        || ops.first().and_then(candidate).is_none()
    {
        return false;
    }
    // Preserve TITLE -> DEFERRED order. Neither acquisition stalls the API caller.
    let Ok(title) = TITLE.try_lock() else {
        return false;
    };
    let Some(Shared(title)) = title.as_ref() else {
        return false;
    };
    if !title.host.backend.can_publish_raw_heap() {
        return false;
    }
    let Ok(mut queue) = DEFERRED.try_lock() else {
        return false;
    };
    if !queue.is_empty() {
        return false;
    }

    let published = ops
        .iter()
        .take_while(|op| {
            candidate(op)
                .is_some_and(|(handle, record)| title.host.publish_raw_descriptor(handle, record))
        })
        .count();
    if published == 0 {
        return false;
    }

    // Preserve the whole copy's order if only a prefix was eligible.
    queue.extend_from_slice(&ops[published..]);
    if !queue.is_empty() {
        frame_time::count(Metric::MirrorsDeferred, queue.len() as u64);
        DEFERRED_ANY.store(true, Ordering::Release);
        super::super::timer_wake::wake();
    }
    drop(queue);
    static PUBLISHED: AtomicU64 = AtomicU64::new(0);
    let before = PUBLISHED.fetch_add(published as u64, Ordering::Relaxed);
    let total = before + published as u64;
    if before == 0 || before / 1024 != total / 1024 {
        tracing::info!(published = total, "raw heap publication");
    }
    true
}

pub(super) fn compare(title: &MetalTitle, handle: u64, record: [u8; 12]) {
    if NativeHost::<Metal>::checks_raw_heap_generations() {
        title.host.check_raw_heap_generation(handle, record);
    }
    if mode() != Mode::Check {
        return;
    }
    let Some(matched) = title.host.compare_raw_descriptor(handle, record) else {
        return;
    };
    static COMPARED: AtomicU64 = AtomicU64::new(0);
    static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
    if !matched {
        DIFFERENCES.fetch_add(1, Ordering::Relaxed);
    }
    let compared = COMPARED.fetch_add(1, Ordering::Relaxed) + 1;
    if compared == 1 || compared.is_multiple_of(1024) || !matched {
        let differences = DIFFERENCES.load(Ordering::Relaxed);
        tracing::info!(compared, differences, "raw heap publication check");
    }
}
