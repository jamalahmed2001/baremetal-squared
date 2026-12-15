use super::entries::Entries;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrepMode {
    Off,
    On,
    Verify,
}

impl PrepMode {
    pub(crate) fn read(switch: &baremetal_core::switches::Switch) -> Self {
        Self::from_value(&switch.value())
    }

    pub(crate) fn from_value(value: &str) -> Self {
        match value {
            "1" => Self::On,
            "verify" => Self::Verify,
            _ => Self::Off,
        }
    }
}

#[cold]
pub(super) fn entries<T>(entries: &Entries<T>, range: Range<usize>, mut f: impl FnMut(usize, &T)) {
    let (mut reference, mut candidate) = (Vec::new(), Vec::new());
    entries.walk(range.clone(), false, |i, v| reference.push((i, v)));
    entries.walk(range.clone(), true, |i, v| candidate.push((i, v)));
    if !reference
        .iter()
        .zip(&candidate)
        .all(|(&(a, v), &(b, w))| a == b && std::ptr::eq(v, w))
        || reference.len() != candidate.len()
    {
        static MISMATCHES: AtomicU64 = AtomicU64::new(0);
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(
            baremetal_metal::frame_time::Metric::EntriesPageLiveMismatch,
            1,
        );
        let mismatch = MISMATCHES.fetch_add(1, Relaxed) + 1;
        if mismatch <= 64 {
            tracing::warn!(
                mismatch,
                ?range,
                reference = reference.len(),
                candidate = candidate.len(),
                "descriptor entry page walk differed from the reference"
            );
        }
    }
    for (i, v) in reference {
        f(i, v);
    }
}
