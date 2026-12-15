//! Counting and logging of guest descriptors the GPU translation refuses (#46).

use crate::frame_time::{self, Metric};
use baremetal_backend::guest_descriptor::GuestReject;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Rejections logged in full per run.
const LOGGED: usize = 16;
static NOTED: AtomicUsize = AtomicUsize::new(0);

fn metric(reason: GuestReject) -> Metric {
    match reason {
        GuestReject::Range => Metric::GuestRejectRange,
        GuestReject::NoPair => Metric::GuestRejectNoPair,
        GuestReject::Mixed => Metric::GuestRejectMixed,
        GuestReject::NullPair => Metric::GuestRejectNullPair,
        GuestReject::PastEnd => Metric::GuestRejectPastEnd,
    }
}

/// Splits an id of the kernel's feedback list into the job entry and its reason.
pub fn split(raw: u32) -> (u32, Option<GuestReject>) {
    (
        raw & ((1 << GuestReject::SHIFT) - 1),
        GuestReject::from_code(raw >> GuestReject::SHIFT),
    )
}

/// Counts one refused slot under its reason; the first [`LOGGED`] of a run are logged with
/// their V# words. `late` says whether the kernel refused it (the slot was null for a
/// submission) or the CPU before staging.
pub fn note(slot: u32, v: [u32; 4], reason: Option<GuestReject>, late: bool) {
    if let Some(reason) = reason {
        frame_time::count(metric(reason), 1);
    }
    if NOTED.load(Relaxed) < LOGGED && NOTED.fetch_add(1, Relaxed) < LOGGED {
        tracing::warn!(
            slot,
            v = ?v.map(|w| format!("{w:#010x}")),
            reason = reason.map_or("unknown", GuestReject::name),
            late,
            "Metal guest descriptor refused (#46)"
        );
    }
}
