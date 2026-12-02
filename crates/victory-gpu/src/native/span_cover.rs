//! Lock-free-to-query side table of live title spans for `VICTORY_TRACE_AV`.
//!
//! Updated when `VICTORY_TRACE_TITLE_WRITE=1` (same switch as the host CPU write
//! ring): `NativeHost` span insert/remove notes `(start, size, pieces, version)`.
//! Crash paths query without taking `TITLE`, so av-trace can name the wrap that
//! covers `r11`/`r15` when `describe` only shows `gpu: -`.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct SpanCover {
    pub start: usize,
    pub size: usize,
    pub pieces: usize,
    pub version: u64,
    pub at: Instant,
}

static SPANS: Mutex<BTreeMap<usize, SpanCover>> = Mutex::new(BTreeMap::new());

fn tracing_on() -> bool {
    victory_platform::mem::title_write_trace_on()
}

/// Record or refresh a live span. No-op unless `VICTORY_TRACE_TITLE_WRITE=1`.
pub fn note(start: usize, size: usize, pieces: usize, version: u64) {
    if size == 0 || !tracing_on() {
        return;
    }
    let mut g = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    g.insert(
        start,
        SpanCover {
            start,
            size,
            pieces,
            version,
            at: Instant::now(),
        },
    );
}

/// Drop a span that left the host cache. No-op unless tracing is on.
pub fn forget(start: usize, size: usize) {
    if size == 0 || !tracing_on() {
        return;
    }
    let mut g = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if g.get(&start).is_some_and(|s| s.size == size) {
        g.remove(&start);
    }
}

/// Live span covering `addr`, with age in ms (try-lock; `None` if busy or absent).
pub fn covering(addr: usize) -> Option<(SpanCover, u64)> {
    let g = SPANS.try_lock().ok()?;
    let now = Instant::now();
    let (&start, span) = g.range(..=addr).next_back()?;
    if addr >= start && addr < start.saturating_add(span.size) {
        let age = now.duration_since(span.at).as_millis() as u64;
        Some((*span, age))
    } else {
        None
    }
}

/// Compact `span=` fragment for av-trace (`none` when absent / tracing off / busy).
pub fn line(addr: usize) -> String {
    covering(addr).map_or_else(
        || "none".into(),
        |(s, age)| {
            format!(
                "{:#x}+{:#x}:pieces{}:v{}:{age}ms",
                s.start, s.size, s.pieces, s.version
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covering_finds_noted_span() {
        // Bypass the env gate for the unit test.
        let mut g = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(
            0x1000,
            SpanCover {
                start: 0x1000,
                size: 0x2000,
                pieces: 0,
                version: 7,
                at: Instant::now(),
            },
        );
        drop(g);
        let (s, _age) = covering(0x1800).expect("cover");
        assert_eq!(s.start, 0x1000);
        assert_eq!(s.size, 0x2000);
        assert_eq!(s.version, 7);
        assert!(covering(0x4000).is_none());
        forget(0x1000, 0x2000);
        // forget is gated; remove directly for cleanup.
        SPANS.lock().unwrap_or_else(|e| e.into_inner()).remove(&0x1000);
    }
}
