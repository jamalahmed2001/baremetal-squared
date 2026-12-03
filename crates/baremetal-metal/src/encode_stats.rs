//! CPU encoder work attributed to the execution path that performed it.

use crate::metal::Metal;
use crate::resources::{Pass, PassSubmission};
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

macro_rules! fallback_reasons {
    ($($reason:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub(crate) enum Fallback { $($reason),+ }
        const REASONS: &[&str] = &[$($name),+];
    };
}

fallback_reasons! {
    Disabled => "disabled",
    Check => "check",
    Diagnostics => "diagnostics",
    Control => "ordered_control",
    MutableRootArgs => "mutable_root_args",
    Signal => "fence_signal",
    Wait => "fence_wait",
    PacketLimit => "packet_limit",
    PassKind => "pass_kind",
    Sampler => "sampler",
    Bounds => "heap_bounds",
    Backing => "backing_lease",
    Descriptor => "descriptor_kind",
    Generation => "heap_generation",
    Difference => "parity_difference",
    QueueFull => "queue_full",
    WorkerStopped => "worker_stopped",
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Work {
    pub(crate) submissions: u64,
    pub(crate) commands: u64,
    pub(crate) encode: Duration,
}

impl Work {
    const ZERO: Self = Self {
        submissions: 0,
        commands: 0,
        encode: Duration::ZERO,
    };

    fn add(&mut self, commands: u64, encode: Duration) {
        self.submissions += 1;
        self.commands += commands;
        self.encode += encode;
    }
}

pub(crate) struct Snapshot {
    pub(crate) worker: Work,
    pub(crate) ordered: Work,
    reasons: [Work; REASONS.len()],
}

impl Snapshot {
    const fn new() -> Self {
        Self {
            worker: Work::ZERO,
            ordered: Work::ZERO,
            reasons: [Work::ZERO; REASONS.len()],
        }
    }

    pub(crate) fn record(&mut self, fallback: Option<Fallback>, commands: u64, time: Duration) {
        if let Some(reason) = fallback {
            self.ordered.add(commands, time);
            self.reasons[reason as usize].add(commands, time);
        } else {
            self.worker.add(commands, time);
        }
    }

    fn rank(&self, use_time: bool) -> Vec<(&str, Work)> {
        let mut ranked: Vec<_> = REASONS
            .iter()
            .copied()
            .zip(self.reasons)
            .filter(|(reason, work)| {
                work.submissions != 0 && !matches!(*reason, "disabled" | "check")
            })
            .collect();
        ranked.sort_by(|(a_name, a), (b_name, b)| {
            if use_time {
                b.encode
                    .cmp(&a.encode)
                    .then(b.submissions.cmp(&a.submissions))
            } else {
                b.submissions
                    .cmp(&a.submissions)
                    .then(b.encode.cmp(&a.encode))
            }
            .then(a_name.cmp(b_name))
        });
        ranked
    }
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let worker = self.worker;
        let ordered = self.ordered;
        let ms = |duration: Duration| duration.as_secs_f64() * 1e3;
        let percent = |part: f64, other: f64| {
            if part + other > 0.0 {
                100.0 * part / (part + other)
            } else {
                0.0
            }
        };
        write!(
            f,
            " encode_worker_submissions={} encode_ordered_submissions={} encode_worker_commands={} encode_ordered_commands={} encode_ordered_ms={:.3} encode_worker_ms={:.3} encode_worker_submission_pct={:.1} encode_worker_command_pct={:.1} encode_worker_ms_pct={:.1}",
            worker.submissions,
            ordered.submissions,
            worker.commands,
            ordered.commands,
            ms(ordered.encode),
            ms(worker.encode),
            percent(worker.submissions as f64, ordered.submissions as f64),
            percent(worker.commands as f64, ordered.commands as f64),
            percent(ms(worker.encode), ms(ordered.encode)),
        )?;
        for (label, use_time) in [
            ("encode_fallback_count", false),
            ("encode_fallback_ms", true),
        ] {
            write!(f, " {label}=")?;
            let ranked = self.rank(use_time);
            if ranked.is_empty() {
                write!(f, "none")?;
            }
            for (i, (reason, work)) in ranked.into_iter().take(5).enumerate() {
                if i != 0 {
                    write!(f, ",")?;
                }
                if use_time {
                    write!(f, "{reason}:{:.3}", ms(work.encode))?;
                } else {
                    write!(f, "{reason}:{}", work.submissions)?;
                }
            }
        }
        Ok(())
    }
}

static WINDOW: Mutex<Snapshot> = Mutex::new(Snapshot::new());

pub(crate) fn take() -> Snapshot {
    std::mem::replace(
        &mut *WINDOW.lock().unwrap_or_else(|e| e.into_inner()),
        Snapshot::new(),
    )
}

pub(crate) fn commands(work: &PassSubmission<'_, Metal>) -> u64 {
    work.passes
        .iter()
        .map(|pass| match pass {
            Pass::Compute(items) => items.len() as u64,
            Pass::Render(pass) => pass
                .draws
                .len()
                .max(usize::from(!pass.color.is_empty() || pass.depth.is_some()))
                as u64,
            Pass::Blit(ops) => ops.len() as u64,
            Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => 1,
        })
        .sum()
}

pub(crate) struct Sample(Instant, Option<Fallback>, u64);

impl Sample {
    pub(crate) fn new(fallback: Option<Fallback>, commands: impl FnOnce() -> u64) -> Option<Self> {
        if !crate::frame_time::enabled() {
            return None;
        }
        let commands = commands();
        Some(Self(Instant::now(), fallback, commands))
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        let time = self.0.elapsed();
        WINDOW
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record(self.1, self.2, time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn share_and_top_causes_use_independent_rankings() {
        let mut snapshot = Snapshot::new();
        snapshot.record(None, 8, Duration::from_millis(2));
        snapshot.record(Some(Fallback::Sampler), 1, Duration::from_millis(1));
        snapshot.record(Some(Fallback::Sampler), 1, Duration::from_millis(1));
        snapshot.record(Some(Fallback::Backing), 0, Duration::from_millis(6));
        let line = snapshot.to_string();
        assert!(line.contains("encode_worker_submission_pct=25.0"));
        assert!(line.contains("encode_worker_command_pct=80.0"));
        assert!(line.contains("encode_worker_ms_pct=20.0"));
        assert!(line.contains("encode_fallback_count=sampler:2,backing_lease:1"));
        assert!(line.contains("encode_fallback_ms=backing_lease:6.000,sampler:2.000"));
    }
}
