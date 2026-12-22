//! `BAREMETAL_PASS_TIMING=1`: GPU time per pass (#460), off by default.
//!
//! The host otherwise times whole command buffers (`GPUEndTime - GPUStartTime`), so a slow pass in
//! a world frame cannot be told from the others. With the switch, each compute, render and blit pass
//! of a submission gets two timestamp samples, at the start and the end of its encoder, through its
//! pass descriptor (`sampleBufferAttachments`; Apple GPUs sample at stage boundaries only, not
//! between dispatches or draws). One `MTLCounterSampleBuffer` per command buffer holds them; when
//! the command buffer completes, they are resolved and each pass's time is added to its key: the
//! names of its pipelines (or their addresses) and its dispatch or draw count. About every 10
//! seconds one `pass timing` line lists the passes that took the most GPU time since the last line,
//! with the total, the share of the command buffers' own GPU time that the passes cover and the
//! command buffers not sampled. A `pass timing by program` line follows: every timed pass's time
//! added to its programs (a pass of several programs is shared among them by dispatch or draw
//! count, an estimate), the longest first, with the share of the passes' time they hold.
//!
//! A device without timestamp counters at stage boundaries logs that once and times nothing. A
//! submission split into pieces (`BAREMETAL_PASSES_PER_BUFFER`), one whose sample buffer could not
//! be made and one the GPU failed are not timed: they are the `not sampled` count.
//!
//! GPU timestamps are converted to nanoseconds by the device's own correlation of its GPU and CPU
//! clocks (`sampleTimestamps:gpuTimestamp:`), taken when timing starts and again at each line.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

/// How often a `pass timing` line is logged.
const EVERY: Duration = Duration::from_secs(10);
/// How many passes a line names.
const TOP: usize = 12;
/// How many programs the `by program` line names.
const TOP_PROGRAMS: usize = 40;

/// Whether the switch is on.
pub(crate) fn asked() -> bool {
    asked_value(std::env::var("BAREMETAL_PASS_TIMING").ok().as_deref())
}

/// Whether `BAREMETAL_PASS_TIMING_SPLIT_COMPUTE=1` is on (default off, only active alongside
/// `BAREMETAL_PASS_TIMING=1`).
pub(crate) fn split_compute_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        asked_value(
            std::env::var("BAREMETAL_PASS_TIMING_SPLIT_COMPUTE")
                .ok()
                .as_deref(),
        )
    })
}

/// Whether the switch is on for `v`, its value: anything but unset, empty or `0`. A value meant as
/// an interval or a repeat count (`=12`) turns it on rather than off without a word.
fn asked_value(v: Option<&str>) -> bool {
    v.is_some_and(|v| !matches!(v.trim(), "" | "0"))
}

/// What the timed passes added up to since the last line.
#[derive(Default)]
pub(crate) struct Totals {
    /// Per key: passes seen, GPU ticks.
    passes: HashMap<String, (u64, u64)>,
    /// Per program: dispatches or draws, GPU ticks (its share of each pass).
    programs: HashMap<String, (u64, f64)>,
    /// GPU ticks of the passes of several programs, shared among them by count.
    shared: u64,
    /// The command buffers' own GPU time (seconds) and how many there were.
    buffers: (f64, u64),
    /// Command buffers not sampled.
    unsampled: u64,
    since: Option<Instant>,
}

impl Totals {
    /// Adds one timed pass of `ticks`.
    fn add(&mut self, key: &Key, ticks: u64) {
        let e = self.passes.entry(key.text.clone()).or_default();
        e.0 += 1;
        e.1 += ticks;
        let all = key.programs.iter().map(|p| p.1).sum::<usize>().max(1) as f64;
        if key.programs.len() > 1 {
            self.shared += ticks;
        }
        for (name, n) in &key.programs {
            let share = ticks as f64 * *n as f64 / all;
            match self.programs.get_mut(name) {
                Some(e) => *e = (e.0 + *n as u64, e.1 + share),
                None => {
                    self.programs.insert(name.clone(), (*n as u64, share));
                }
            }
        }
    }
}

/// Counts a command buffer not sampled.
fn unsampled(totals: &Mutex<Totals>) {
    totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner).unsampled += 1;
}

/// Timing for one device.
pub(crate) struct PassTiming {
    set: Retained<ProtocolObject<dyn MTLCounterSet>>,
    totals: Arc<Mutex<Totals>>,
    /// The device's CPU (ns) and GPU clocks when timing started.
    start: (u64, u64),
    /// Split compute passes by contiguous pipeline run (`BAREMETAL_PASS_TIMING_SPLIT_COMPUTE=1`).
    split_compute: bool,
}

/// Two clocks read together: CPU in nanoseconds, GPU in its ticks.
fn clocks(dev: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    // SAFETY: both pointers are valid for one write each.
    unsafe {
        dev.sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu))
    };
    (cpu, gpu)
}

impl PassTiming {
    /// Timing on `dev` if the switch is on and the device can sample timestamps at stage
    /// boundaries; otherwise `None` (logged once when the switch is on).
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Option<PassTiming> {
        if !asked() {
            return None;
        }
        Self::on_with_split(dev, split_compute_asked())
    }

    /// [`Self::new`] whatever the switch says.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn on(dev: &ProtocolObject<dyn MTLDevice>) -> Option<PassTiming> {
        Self::on_with_split(dev, false)
    }

    pub(crate) fn on_with_split(
        dev: &ProtocolObject<dyn MTLDevice>,
        split_compute: bool,
    ) -> Option<PassTiming> {
        if !dev.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
            tracing::warn!("pass timing: this GPU samples no counters at stage boundaries; nothing is timed");
            return None;
        }
        // SAFETY: a static string of the framework.
        let wanted = unsafe { MTLCommonCounterSetTimestamp };
        let sets = dev.counterSets()?;
        let set = (0..sets.count()).map(|i| sets.objectAtIndex(i)).find(|s| s.name().to_string() == wanted.to_string());
        let Some(set) = set else {
            tracing::warn!("pass timing: this GPU has no timestamp counter set; nothing is timed");
            return None;
        };
        if split_compute {
            tracing::info!(
                "pass timing: on (BAREMETAL_PASS_TIMING + BAREMETAL_PASS_TIMING_SPLIT_COMPUTE); a line about every {}s",
                EVERY.as_secs()
            );
        } else {
            tracing::info!("pass timing: on (BAREMETAL_PASS_TIMING); a line about every {}s", EVERY.as_secs());
        }
        Some(PassTiming { set, totals: Arc::default(), start: clocks(dev), split_compute })
    }

    /// Whether compute passes are split into one timed encoder per contiguous pipeline run.
    #[inline]
    pub(crate) fn split_compute(&self) -> bool {
        self.split_compute
    }

    /// A sample buffer for a command buffer of `passes` passes.
    pub(crate) fn samples(&self, dev: &ProtocolObject<dyn MTLDevice>, passes: usize) -> Option<Samples> {
        if passes == 0 {
            return None;
        }
        let d = MTLCounterSampleBufferDescriptor::new();
        d.setCounterSet(Some(&self.set));
        d.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: two samples per pass; Metal checks the count against its own limit.
        unsafe { d.setSampleCount(2 * passes) };
        let buf = match dev.newCounterSampleBufferWithDescriptor_error(&d) {
            Ok(b) => b,
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("pass timing: no sample buffer: {}", e.localizedDescription()));
                self.unsampled();
                return None;
            }
        };
        Some(Samples { buf, keys: Vec::new(), cap: passes })
    }

    /// Counts a command buffer not sampled (a submission split into pieces, say).
    pub(crate) fn unsampled(&self) {
        unsampled(&self.totals);
    }

    /// Each key's passes and GPU ticks since the last line, and the command buffers counted.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> (Vec<(String, u64, u64)>, u64) {
        let t = self.totals.lock().unwrap();
        (t.passes.iter().map(|(k, &(n, ticks))| (k.clone(), n, ticks)).collect(), t.buffers.1)
    }

    /// Per-program `(name, dispatches_or_draws, ticks)` plus `shared` ticks from multi-program passes.
    #[cfg(test)]
    pub(crate) fn program_snapshot(&self) -> (Vec<(String, u64, f64)>, u64, u64) {
        let t = self.totals.lock().unwrap();
        (
            t.programs.iter().map(|(k, &(n, ticks))| (k.clone(), n, ticks)).collect(),
            t.shared,
            t.buffers.1,
        )
    }

    /// What to move into a command buffer's completed handler.
    pub(crate) fn sink(&self, dev: &Retained<ProtocolObject<dyn MTLDevice>>) -> Sink {
        Sink { totals: self.totals.clone(), dev: dev.clone(), start: self.start }
    }
}

/// The samples of one command buffer's passes, in order.
pub(crate) struct Samples {
    buf: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    keys: Vec<Key>,
    cap: usize,
}

impl Samples {
    /// The start and end sample indices of the next pass, named `key`; `None` when full.
    fn next(&mut self, key: Key) -> Option<(usize, usize)> {
        if self.keys.len() >= self.cap {
            return None;
        }
        let n = self.keys.len();
        self.keys.push(key);
        Some((2 * n, 2 * n + 1))
    }

    /// A compute pass descriptor that samples the next pass.
    pub(crate) fn compute(
        &mut self,
        key: Key,
        dispatch_type: MTLDispatchType,
    ) -> Option<Retained<MTLComputePassDescriptor>> {
        let (a, b) = self.next(key)?;
        let d = MTLComputePassDescriptor::computePassDescriptor();
        d.setDispatchType(dispatch_type);
        // SAFETY: index 0 of the attachment array always exists; the indices are inside the buffer.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(&self.buf));
            s.setStartOfEncoderSampleIndex(a);
            s.setEndOfEncoderSampleIndex(b);
        }
        Some(d)
    }

    /// A blit pass descriptor that samples the next pass.
    pub(crate) fn blit(&mut self, key: Key) -> Option<Retained<MTLBlitPassDescriptor>> {
        let (a, b) = self.next(key)?;
        let d = MTLBlitPassDescriptor::blitPassDescriptor();
        // SAFETY: as for `compute`.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(&self.buf));
            s.setStartOfEncoderSampleIndex(a);
            s.setEndOfEncoderSampleIndex(b);
        }
        Some(d)
    }

    /// Samples the next pass, a render pass described by `d`: from the start of its vertex stage
    /// to the end of its fragment stage.
    pub(crate) fn render(&mut self, d: &MTLRenderPassDescriptor, key: Key) {
        let Some((a, b)) = self.next(key) else { return };
        // SAFETY: as for `compute`; the stages not named take no sample.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(&self.buf));
            s.setStartOfVertexSampleIndex(a);
            s.setEndOfVertexSampleIndex(MTLCounterDontSample);
            s.setStartOfFragmentSampleIndex(MTLCounterDontSample);
            s.setEndOfFragmentSampleIndex(b);
        }
    }

    /// Each sampled pass's key and GPU ticks (a pass whose samples did not resolve is left out).
    fn resolve(&self) -> Vec<(&Key, u64)> {
        let n = self.keys.len();
        if n == 0 {
            return Vec::new();
        }
        // SAFETY: the range is inside the buffer, which the completed command buffer wrote.
        let Some(data) = (unsafe { self.buf.resolveCounterRange(NSRange::new(0, 2 * n)) }) else {
            return Vec::new();
        };
        let bytes = data.to_vec();
        let at = |i: usize| bytes.get(8 * i..8 * i + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
        self.keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let (a, b) = (at(2 * i)?, at(2 * i + 1)?);
                // An omitted or failed sample reads 0 or `MTLCounterErrorValue` (all ones).
                // `checked_sub`: a sample that went backwards is dropped, never subtracted.
                (a != 0 && b != u64::MAX).then(|| b.checked_sub(a).map(|d| (k, d))).flatten()
            })
            .collect()
    }
}

/// Adds a completed command buffer's passes to the totals, and logs a line when one is due.
pub(crate) struct Sink {
    totals: Arc<Mutex<Totals>>,
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    start: (u64, u64),
}

impl Sink {
    pub(crate) fn add(&self, samples: &Samples, buffer_gpu_seconds: f64) {
        let times = samples.resolve();
        let mut t = self.totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, ticks) in times {
            t.add(k, ticks);
        }
        t.buffers.0 += buffer_gpu_seconds;
        t.buffers.1 += 1;
        let since = *t.since.get_or_insert_with(Instant::now);
        if since.elapsed() < EVERY {
            return;
        }
        let ns_per_tick = ns_per_tick(self.start, clocks(&self.dev));
        let (line, programs) = report(&t, ns_per_tick);
        *t = Totals { since: Some(Instant::now()), ..Totals::default() };
        drop(t);
        tracing::info!("pass timing: {line}");
        tracing::info!("pass timing by program: {programs}");
    }

    /// Counts a command buffer not sampled (one the GPU failed).
    pub(crate) fn unsampled(&self) {
        unsampled(&self.totals);
    }
}

/// Nanoseconds per GPU tick from two readings of both clocks (1 when the GPU clock did not move).
fn ns_per_tick(a: (u64, u64), b: (u64, u64)) -> f64 {
    let (cpu, gpu) = (b.0.saturating_sub(a.0), b.1.saturating_sub(a.1));
    if gpu == 0 { 1.0 } else { cpu as f64 / gpu as f64 }
}

/// The lines for `t`: the total, the share of command-buffer time, the command buffers not sampled,
/// then the top passes; and the programs, longest first.
fn report(t: &Totals, ns_per_tick: f64) -> (String, String) {
    let ms = |ticks: f64| ticks * ns_per_tick / 1e6;
    let mut passes: Vec<(&String, u64, f64)> = t.passes.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks as f64))).collect();
    passes.sort_by(|a, b| b.2.total_cmp(&a.2));
    let total: f64 = passes.iter().map(|p| p.2).sum();
    let buffers_ms = t.buffers.0 * 1e3;
    let share = if buffers_ms > 0.0 { 100.0 * total / buffers_ms } else { 0.0 };
    let mut line = format!(
        "{:.1} ms in {} passes over {} command buffers ({:.1} ms, {share:.0}% covered), {} not sampled; top:",
        total,
        passes.iter().map(|p| p.1).sum::<u64>(),
        t.buffers.1,
        buffers_ms,
        t.unsampled
    );
    for (k, n, ms) in passes.iter().take(TOP) {
        line.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    let mut programs: Vec<(&String, u64, f64)> = t.programs.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks))).collect();
    programs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
    let named: f64 = programs.iter().take(TOP_PROGRAMS).map(|p| p.2).sum();
    let pct = |part: f64| if total > 0.0 { 100.0 * part / total } else { 0.0 };
    let mut by = format!(
        "{} programs; the top {} hold {:.0}% of {total:.1} ms; {:.0}% is from passes of several programs, shared by count:",
        programs.len(),
        programs.len().min(TOP_PROGRAMS),
        pct(named),
        pct(ms(t.shared as f64)),
    );
    for (k, n, ms) in programs.iter().take(TOP_PROGRAMS) {
        by.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    (line, by)
}

/// What a pass is filed under: its key, and its programs with their dispatch or draw counts.
pub(crate) struct Key {
    text: String,
    programs: Vec<(String, usize)>,
}

/// The key of a pass: its pipelines' names (or addresses), each once with its count, and what it
/// holds in all (`what`: "dispatches", "draws", "ops"). A pass of no pipeline (a blit, a render
/// pass that only clears) is filed under its kind as a program.
pub(crate) fn key(kind: &str, what: &str, count: usize, pipes: &[(String, usize)]) -> Key {
    let mut k = format!("{kind} {count} {what}");
    for (name, n) in pipes.iter().take(4) {
        k.push_str(&format!(" {name}x{n}"));
    }
    if pipes.len() > 4 {
        k.push_str(&format!(" +{}", pipes.len() - 4));
    }
    let programs = if pipes.is_empty() { vec![(format!("{kind} (no pipeline)"), 1)] } else { pipes.to_vec() };
    Key { text: k, programs }
}

/// Counts the distinct values of `ids`, in first-seen order.
pub(crate) fn tally(ids: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut seen: Vec<(usize, usize)> = Vec::new();
    for k in ids {
        match seen.iter_mut().find(|(p, _)| *p == k) {
            Some((_, n)) => *n += 1,
            None => seen.push((k, 1)),
        }
    }
    seen
}

/// Splits `items` into contiguous index ranges where every active item in a range has the same
/// key (inactive items stay absorbed into the current range or skipped between ranges).
pub(crate) fn contiguous_active_runs<T>(
    items: &[T],
    mut is_active: impl FnMut(&T) -> bool,
    mut key_of: impl FnMut(&T) -> usize,
) -> Vec<std::ops::Range<usize>> {
    let mut runs = Vec::new();
    let mut cur: Option<(usize, usize, usize)> = None; // (start, end_excl, key)
    for (i, item) in items.iter().enumerate() {
        if !is_active(item) {
            continue;
        }
        let k = key_of(item);
        match cur {
            Some((start, _, cur_k)) if cur_k == k => {
                cur = Some((start, i + 1, cur_k));
            }
            Some((start, end, _)) => {
                runs.push(start..end);
                cur = Some((i, i + 1, k));
            }
            None => {
                cur = Some((i, i + 1, k));
            }
        }
    }
    if let Some((start, end, _)) = cur {
        runs.push(start..end);
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_for_any_value_but_zero() {
        assert!(!asked_value(None), "unset is off");
        assert!(!asked_value(Some("")), "empty is off");
        assert!(!asked_value(Some("0")), "0 is off");
        assert!(!asked_value(Some(" 0 ")), "0 with spaces is off");
        assert!(asked_value(Some("1")), "1 is on");
        assert!(asked_value(Some("12")), "a value meant as a count is on, not silently off");
        assert!(asked_value(Some("true")), "any other value is on");
    }

    #[test]
    fn the_report_ranks_passes_by_time_and_shares_the_buffers_time() {
        let mut t = Totals::default();
        let slow = key("compute", "dispatches", 1, &[("slow".into(), 1)]);
        t.add(&slow, 1_500_000);
        t.add(&slow, 1_500_000);
        t.add(&key("blit", "ops", 1, &[]), 1_000_000);
        t.buffers = (0.008, 2);
        t.unsampled = 3;
        let (line, _) = report(&t, 1.0);
        assert!(
            line.starts_with("4.0 ms in 3 passes over 2 command buffers (8.0 ms, 50% covered), 3 not sampled"),
            "{line}"
        );
        let slow = line.find("slowx1").unwrap();
        let blit = line.find("blit 1 ops").unwrap();
        assert!(slow < blit, "the longest first: {line}");
    }

    #[test]
    fn every_pass_adds_to_its_programs_shared_by_count() {
        let mut t = Totals::default();
        // 4 ms over 3 dispatches of a and 1 of b; then 2 ms of b alone; then a 1 ms blit.
        t.add(&key("compute", "dispatches", 4, &[("a".into(), 3), ("b".into(), 1)]), 4_000_000);
        t.add(&key("compute", "dispatches", 2, &[("b".into(), 2)]), 2_000_000);
        t.add(&key("blit", "ops", 5, &[]), 1_000_000);
        let (_, by) = report(&t, 1.0);
        assert!(
            by.starts_with("3 programs; the top 3 hold 100% of 7.0 ms; 57% is from passes of several programs"),
            "{by}"
        );
        let a = by.find("[3.00 ms x3: a]").expect(&by);
        let b = by.find("[3.00 ms x3: b]").expect(&by);
        let blit = by.find("[1.00 ms x1: blit (no pipeline)]").expect(&by);
        assert!(a < b && b < blit, "the longest first, ties by name: {by}");
    }

    #[test]
    fn keys_name_each_pipeline_once_with_its_count() {
        let t = tally([5, 7, 5, 5].into_iter());
        assert_eq!(t, vec![(5, 3), (7, 1)]);
        let pipes: Vec<(String, usize)> = t.iter().map(|&(k, n)| (format!("p{k}"), n)).collect();
        assert_eq!(key("render", "draws", 4, &pipes).text, "render 4 draws p5x3 p7x1");
    }

    #[test]
    fn ticks_convert_by_the_two_clocks() {
        assert_eq!(ns_per_tick((100, 10), (300, 110)), 2.0);
        assert_eq!(ns_per_tick((100, 10), (300, 10)), 1.0);
    }

    #[test]
    fn contiguous_active_runs_groups_same_program_and_skips_inactive() {
        // (active, program_id)
        let items = [
            (false, 9),
            (true, 1),
            (true, 1),
            (false, 2),
            (true, 1),
            (true, 2),
            (true, 3),
            (true, 3),
            (false, 3),
            (true, 1),
        ];
        let runs = contiguous_active_runs(&items, |x| x.0, |x| x.1);
        assert_eq!(runs, vec![1..5, 5..6, 6..8, 9..10]);
        assert!(contiguous_active_runs(&[(false, 1), (false, 2)], |x| x.0, |x| x.1).is_empty());
    }
}
