//! Keep external submission boundaries and join bounded clear-only internal pieces.

use crate::frame_time::{self, Metric};
use crate::metal::{Metal, Queue};
use crate::resources::{Pass, PassSubmission, SubmitFailure};
use objc2_metal::MTLSharedEvent;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

fn enabled() -> bool {
    static COALESCE: OnceLock<bool> = OnceLock::new();
    let enabled = *COALESCE
        .get_or_init(|| std::env::var("BAREMETAL_COALESCE_CLEAR_CBS").as_deref() == Ok("1"));
    #[cfg(test)]
    let enabled = TEST_MODE.with(|mode| mode.get()).unwrap_or(enabled);
    enabled
}

/// The selected tail is detached from older callbacks when the queue commits again.
#[derive(Clone, Default)]
pub(crate) struct Tail(Arc<Mutex<Option<Arc<AtomicBool>>>>);

impl Tail {
    pub(crate) fn begin(&self) -> Option<Arc<AtomicBool>> {
        if !enabled() {
            return None;
        }
        let token = Arc::new(AtomicBool::new(false));
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(token.clone());
        Some(token)
    }

    pub(crate) fn complete(token: &Option<Arc<AtomicBool>>) {
        if let Some(token) = token {
            token.store(true, Ordering::Release);
        }
    }

    pub(crate) fn invalidate(&self) {
        if enabled() {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    fn completed(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|tail| tail.load(Ordering::Acquire))
    }
}

pub(super) fn signal_after_completed(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
) -> Result<bool, SubmitFailure> {
    let [(fence, value)] = work.signals else {
        return Ok(false);
    };
    if !enabled()
        || metal.trace_fails
        || metal.pass_timing.is_some()
        || !work.waits.is_empty()
        || !work.passes.is_empty()
        || !queue.4.completed()
    {
        return Ok(false);
    }
    let events = fence
        .encode_signal(&metal.dev, *value)
        .map_err(|error| SubmitFailure::uncommitted(error.to_string()))?;
    for (event, raw) in events {
        if event.signaledValue() < raw {
            event.setSignaledValue(raw);
        }
    }
    frame_time::count(Metric::CbsCoalesced, 1);
    super::notify_completion();
    Ok(true)
}

enum Boundaries {
    Fixed { limit: usize, end: usize },
    Planned(std::vec::IntoIter<usize>),
}

pub(super) struct Cuts {
    boundaries: Boundaries,
    next: Option<usize>,
    piece: u64,
}

impl Cuts {
    pub(super) fn new(passes: &[Pass<'_, Metal>], limit: usize) -> Self {
        let enabled = enabled();
        Self::plan(passes, limit, enabled)
    }

    fn plan(passes: &[Pass<'_, Metal>], limit: usize, enabled: bool) -> Self {
        let mut result = Self {
            boundaries: Boundaries::Fixed {
                limit,
                end: passes.len(),
            },
            next: (limit != 0 && limit < passes.len()).then_some(limit),
            piece: 0,
        };
        if enabled && result.splits() {
            let mut kept = Vec::new();
            let mut prior_clear = None;
            let mut joined = 0;
            for (index, chunk) in passes.chunks(limit).enumerate() {
                let clear = bounded_clear_chunk(chunk);
                if index > 0 {
                    if clear.is_some() && prior_clear == clear && joined < 2 {
                        joined += 1;
                    } else {
                        kept.push(index * limit);
                        joined = 0;
                    }
                }
                prior_clear = clear;
            }
            let removed = (passes.len() - 1) / limit - kept.len();
            frame_time::count(Metric::CbsCoalesced, removed as u64);
            let mut remaining = kept.into_iter();
            result.next = remaining.next();
            result.boundaries = Boundaries::Planned(remaining);
        }
        result
    }

    pub(super) fn splits(&self) -> bool {
        self.next.is_some()
    }

    pub(super) fn after(&mut self, pass: usize) -> Option<u64> {
        if self.next != Some(pass + 1) {
            return None;
        }
        self.piece += 1;
        self.next = match &mut self.boundaries {
            Boundaries::Fixed { limit, end } => {
                let next = (pass + 1).saturating_add(*limit);
                (next < *end).then_some(next)
            }
            Boundaries::Planned(cuts) => cuts.next(),
        };
        Some(self.piece)
    }
}

fn bounded_clear_chunk(chunk: &[Pass<'_, Metal>]) -> Option<usize> {
    const MAX_PIXELS: u64 = 4 * 1024 * 1024;
    let mut pixels = 0;
    let mut texture = None;
    for pass in chunk {
        let Pass::ClearColorRects { target, rects, .. } = pass else {
            return None;
        };
        let key = objc2::rc::Retained::as_ptr(&target.tex) as usize;
        if rects.len() > 4 || texture.is_some_and(|id| id != key) {
            return None;
        }
        texture = Some(key);
        for rect in *rects {
            let width = i64::from(rect.right).abs_diff(i64::from(rect.left));
            let height = i64::from(rect.bottom).abs_diff(i64::from(rect.top));
            pixels = u64::saturating_add(pixels, width.saturating_mul(height));
            if pixels > MAX_PIXELS {
                return None;
            }
        }
    }
    texture
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{
        BlitOp, ClearRect, Format, GraphicsBackend, PassSubmission, ResourceBackend, TextureDesc,
    };

    fn replay(coalesce: bool, residency: bool) -> ([u8; 16], u64) {
        TEST_MODE.with(|mode| mode.set(Some(coalesce)));
        let metal = Metal::new()
            .unwrap()
            .with_passes_per_buffer(1)
            .with_residency_sets(residency);
        let writer = metal.create_queue().unwrap();
        let reader = metal.create_queue().unwrap();
        let input = metal.create_fence(0).unwrap();
        let rendered = metal.create_fence(0).unwrap();
        let copied = metal.create_fence(0).unwrap();
        let desc = TextureDesc {
            render_target: true,
            ..TextureDesc::d2(Format::Rgba8Unorm, 4, 1)
        };
        let target = metal.create_texture(&desc).unwrap();
        let result = metal.create_texture(&desc).unwrap();
        let full = [ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 1,
        }];
        let left = [ClearRect {
            left: 0,
            top: 0,
            right: 2,
            bottom: 1,
        }];
        let first = [ClearRect {
            left: 0,
            top: 0,
            right: 1,
            bottom: 1,
        }];
        let passes = [
            Pass::ClearColorRects {
                target: &target,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: &full,
            },
            Pass::ClearColorRects {
                target: &target,
                color: [0.0, 1.0, 0.0, 1.0],
                rects: &left,
            },
            Pass::ClearColorRects {
                target: &target,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: &first,
            },
        ];
        metal
            .submit_passes(
                &writer,
                &PassSubmission {
                    waits: &[(&input, 1)],
                    passes: &passes,
                    signals: &[(&rendered, 1)],
                },
            )
            .unwrap();
        let writer_buffers = metal.command_buffers();
        metal
            .submit_passes(
                &reader,
                &PassSubmission {
                    waits: &[(&rendered, 1)],
                    passes: &[Pass::Blit(vec![BlitOp::CopyTexture {
                        src: &target,
                        src_mip: 0,
                        src_slice: 0,
                        src_origin: [0; 3],
                        size: [4, 1, 1],
                        dst: &result,
                        dst_mip: 0,
                        dst_slice: 0,
                        dst_origin: [0; 3],
                    }])],
                    signals: &[(&copied, 1)],
                },
            )
            .unwrap();
        assert_eq!(metal.completed(&rendered), 0);
        assert_eq!(metal.completed(&copied), 0);
        metal.signal(&input, 1);
        assert!(metal.wait(&copied, 1, 5000));
        assert_eq!(metal.completed(&rendered), 1);
        let mut pixels = [0; 16];
        metal.read_texture(&result, 0, 0, &mut pixels, 16, 0);
        TEST_MODE.with(|mode| mode.set(None));
        (pixels, writer_buffers)
    }

    #[test]
    fn clear_pieces_coalesce_without_crossing_the_wait_or_releasing_its_reader_early() {
        let _flight = crate::gfx::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for residency in [false, true] {
            let (ordered, split) = replay(false, residency);
            let (coalesced, joined) = replay(true, residency);
            assert_eq!(
                ordered,
                [
                    0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255
                ]
            );
            assert_eq!(coalesced, ordered);
            assert_eq!((split, joined), (3, 1));
        }
    }

    #[test]
    fn a_signal_can_share_only_a_successfully_completed_queue_tail() {
        let _flight = crate::gfx::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for coalesce in [false, true] {
            TEST_MODE.with(|mode| mode.set(Some(coalesce)));
            let metal = Metal::new().unwrap();
            let queue = metal.create_queue().unwrap();
            let input = metal.create_fence(0).unwrap();
            let pending = metal.create_fence(0).unwrap();
            let settled = metal.create_fence(0).unwrap();
            let signal = |fence| {
                metal
                    .submit_passes(
                        &queue,
                        &PassSubmission {
                            waits: &[],
                            passes: &[],
                            signals: &[(fence, 1)],
                        },
                    )
                    .unwrap();
            };
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[(&input, 1)],
                        passes: &[],
                        signals: &[],
                    },
                )
                .unwrap();
            signal(&pending);
            assert_eq!(metal.command_buffers(), 2);
            assert_eq!(metal.completed(&pending), 0);
            metal.signal(&input, 1);
            assert!(metal.wait(&pending, 1, 5_000));
            if coalesce {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while !queue.4.completed() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "queue tail did not complete"
                    );
                    std::thread::yield_now();
                }
            }
            signal(&settled);
            assert!(metal.wait(&settled, 1, 5_000));
            assert_eq!(metal.command_buffers(), if coalesce { 2 } else { 3 });
        }
        TEST_MODE.with(|mode| mode.set(None));
    }
}
