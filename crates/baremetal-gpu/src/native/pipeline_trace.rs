//! Per-present counts of requests dropped while looking up a native pipeline.

use std::ops::RangeInclusive;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::title::why;

#[derive(Clone, Copy)]
pub(super) enum Work {
    Draw,
    Mesh,
    Compute,
}

#[derive(Clone, Copy)]
pub(super) enum Skip {
    TranslationPending,
    CompilePending,
    Refused,
}

impl Skip {
    pub(super) fn from_reason(reason: &str) -> Self {
        match reason {
            why::PUT_OFF_TRANSLATION => Self::TranslationPending,
            why::PUT_OFF_COMPILE => Self::CompilePending,
            _ => Self::Refused,
        }
    }
}

struct Counts([[AtomicU64; 3]; 3]);

impl Counts {
    const fn new() -> Self {
        Self([const { [const { AtomicU64::new(0) }; 3] }; 3])
    }

    fn add(&self, work: Work, skip: Skip, records: u32) {
        self.0[work as usize][skip as usize].fetch_add(u64::from(records), Relaxed);
    }

    fn take(&self) -> [[u64; 3]; 3] {
        self.0
            .each_ref()
            .map(|row| row.each_ref().map(|cell| cell.swap(0, Relaxed)))
    }
}

static COUNTS: Counts = Counts::new();

fn parse_window(value: &str) -> Option<RangeInclusive<u64>> {
    let (first, count) = value.split_once(',')?;
    let first: u64 = first.parse().ok()?;
    let count: u64 = count.parse().ok()?;
    let last = first.checked_add(count.checked_sub(1)?)?;
    (first > 0).then_some(first..=last)
}

fn window() -> Option<&'static RangeInclusive<u64>> {
    static WINDOW: OnceLock<Option<RangeInclusive<u64>>> = OnceLock::new();
    WINDOW
        .get_or_init(|| {
            let value = std::env::var("BAREMETAL_TRACE_PIPELINE_SKIPS").ok()?;
            let window = parse_window(&value);
            if window.is_none() {
                tracing::warn!(
                    "BAREMETAL_TRACE_PIPELINE_SKIPS expects <first present>,<count>, both positive"
                );
            }
            window
        })
        .as_ref()
}

pub(super) fn record(work: Work, skip: Skip, records: u32) {
    if let Some(window) = window()
        && records != 0
        && window.contains(&(super::glue::presents() + 1))
    {
        COUNTS.add(work, skip, records);
    }
}

pub(super) fn present(present: u64) {
    if !window().is_some_and(|window| window.contains(&present)) {
        return;
    }
    let [
        [draw_translation_pending, draw_compile_pending, draw_refused],
        [mesh_translation_pending, mesh_compile_pending, mesh_refused],
        [
            compute_translation_pending,
            compute_compile_pending,
            compute_refused,
        ],
    ] = COUNTS.take();
    let (graphics_recorded_total, graphics_encoded_total, _, _) = super::glue::draw_counts();
    tracing::info!(
        present,
        graphics_recorded_total,
        graphics_encoded_total,
        draw_translation_pending,
        draw_compile_pending,
        draw_refused,
        mesh_translation_pending,
        mesh_compile_pending,
        mesh_refused,
        compute_translation_pending,
        compute_compile_pending,
        compute_refused,
        "pipeline skips since previous present"
    );
}

#[test]
fn a_window_names_the_presents_that_close_the_intervals() {
    assert_eq!(parse_window("2112,3"), Some(2112..=2114));
    assert_eq!(parse_window("1,1"), Some(1..=1));
    for invalid in ["", "1", "1,0", "0,10", "1,1,1", "18446744073709551615,2"] {
        assert_eq!(parse_window(invalid), None, "{invalid}");
    }
}

#[test]
fn skipped_records_keep_their_work_kind_and_pipeline_status() {
    let counts = Counts::new();
    counts.add(Work::Draw, Skip::from_reason(why::PUT_OFF_TRANSLATION), 1);
    counts.add(Work::Mesh, Skip::from_reason(why::PUT_OFF_COMPILE), 8);
    counts.add(Work::Mesh, Skip::Refused, 4);
    counts.add(Work::Compute, Skip::from_reason(why::TRANSLATION), 2);
    counts.add(Work::Compute, Skip::from_reason(why::CONVERSION), 1);
    assert_eq!(counts.take(), [[1, 0, 0], [0, 8, 4], [0, 0, 3]]);
    assert_eq!(counts.take(), [[0; 3]; 3]);
}
