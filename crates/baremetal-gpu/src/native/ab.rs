//! Opt-in A/B phases. Publish all overrides together, between presents and submissions.

use baremetal_core::switches::{self, AB_SCHEDULE};
use baremetal_metal::frame_time::{self, Phase};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Switch {
    ProbeOnce = 0,
    PlainReads,
    TextureHelpers,
    PacketPrep,
}

impl Switch {
    const ALL: [(Self, switches::Switch); 4] = [
        (Self::ProbeOnce, switches::PROBE_ONCE_A_FRAME),
        (Self::PlainReads, switches::PLAIN_READS),
        (Self::TextureHelpers, switches::TEXTURE_HELPERS),
        (Self::PacketPrep, switches::PACKET_PREP),
    ];

    fn bit(self) -> u8 {
        1 << self as u8
    }

    #[inline]
    pub(super) fn enabled(self, launch: bool) -> bool {
        Self::resolve(OVERRIDES.load(Relaxed), self, launch)
    }

    #[inline]
    fn resolve(overrides: u8, switch: Self, launch: bool) -> bool {
        let bit = switch.bit();
        if overrides & (bit << 4) != 0 {
            overrides & bit != 0
        } else {
            launch
        }
    }
}

// High nibble selects switches to override. Low nibble holds their values.
static OVERRIDES: AtomicU8 = AtomicU8::new(0);

struct Schedule {
    mask: u8,
    a: u8,
    interval: Duration,
}

impl Schedule {
    fn parse(spec: &str) -> Result<Self, String> {
        let (assignments, interval) = spec.trim().split_once(';').ok_or("expected SET;Ns")?;
        let seconds = interval
            .trim()
            .strip_suffix('s')
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&s| s > 5)
            .ok_or("phase length must be a whole number of seconds greater than 5")?;
        let mut schedule = Self {
            mask: 0,
            a: 0,
            interval: Duration::from_secs(seconds),
        };
        for assignment in assignments.split(',') {
            let (name, value) = assignment
                .split_once('=')
                .ok_or("expected SWITCH=0 or SWITCH=1")?;
            let name = name.trim();
            let Some(&(switch, _)) = Switch::ALL.iter().find(|(_, registered)| {
                registered.name.strip_prefix("BAREMETAL_") == Some(name) || registered.name == name
            }) else {
                return Err(format!(
                    "{name:?} is launch-only or unavailable in this build"
                ));
            };
            let bit = switch.bit();
            if schedule.mask & bit != 0 {
                return Err(format!("{name} appears twice"));
            }
            schedule.mask |= bit;
            match value.trim() {
                "0" => {}
                "1" => schedule.a |= bit,
                _ => return Err(format!("expected 0 or 1 for {name}")),
            }
        }
        Ok(schedule)
    }

    fn next(&self, phase: Option<Phase>, now: Instant) -> Option<Phase> {
        let number = match phase {
            Some(old) if now.duration_since(old.started) < self.interval => return None,
            Some(old) => old.number + 1,
            None => 1,
        };
        Some(Phase {
            number,
            started: now,
        })
    }

    fn overrides(&self, phase: Phase) -> u8 {
        let values = if phase.number.is_multiple_of(2) {
            self.a ^ self.mask
        } else {
            self.a
        };
        self.mask << 4 | values
    }

    fn label(&self, overrides: u8) -> String {
        Switch::ALL
            .iter()
            .filter(|(switch, _)| self.mask & switch.bit() != 0)
            .map(|&(switch, entry)| {
                format!(
                    "{}={}",
                    entry.name,
                    u8::from(Switch::resolve(overrides, switch, false))
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

enum Source {
    File(PathBuf),
    Schedule(Schedule),
    Disabled,
}

impl Source {
    fn parse(spec: &str) -> Self {
        match Schedule::parse(spec) {
            Ok(schedule) => Self::Schedule(schedule),
            Err(error) => {
                tracing::warn!("A/B schedule disabled: {error}");
                Self::Disabled
            }
        }
    }
}

struct Controller {
    source: Source,
    phase: Option<Phase>,
    last_poll: Option<Instant>,
}

impl Controller {
    fn poll(&mut self, now: Instant) {
        let Source::File(path) = &self.source else {
            return;
        };
        if self
            .last_poll
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(1))
        {
            return;
        }
        self.last_poll = Some(now);
        self.source = match std::fs::read_to_string(path) {
            Ok(spec) => Source::parse(&spec),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => {
                tracing::warn!("A/B schedule file disabled: {error}");
                Source::Disabled
            }
        };
    }
}

pub(super) fn present(shown: bool, submit_order: &Mutex<()>) {
    static CONTROLLER: OnceLock<Option<Mutex<Controller>>> = OnceLock::new();
    let controller = CONTROLLER.get_or_init(|| {
        let spec = AB_SCHEDULE.var().ok()?;
        let spec = spec.trim();
        if spec.is_empty() {
            return None;
        }
        let source = match spec.strip_prefix('@') {
            Some(path) => Source::File(path.into()),
            None => Source::parse(spec),
        };
        Some(Mutex::new(Controller {
            source,
            phase: None,
            last_poll: None,
        }))
    });
    let Some(controller) = controller else {
        frame_time::report(None);
        return;
    };
    let mut controller = controller.lock().unwrap_or_else(|e| e.into_inner());
    if !shown && controller.phase.is_some() {
        return;
    }
    let now = Instant::now();
    if shown {
        controller.poll(now);
    }
    let phase = controller.phase;
    if let Source::Schedule(schedule) = &controller.source
        && shown
        && let Some(mut next) = schedule.next(phase, now)
    {
        // The title lock was released by present. Never acquire submission order under it.
        let _submit = submit_order.lock().unwrap_or_else(|e| e.into_inner());
        frame_time::report(phase);
        let overrides = schedule.overrides(next);
        tracing::warn!("ab phase {}: {}", next.number, schedule.label(overrides));
        next.started = Instant::now();
        OVERRIDES.store(overrides, Relaxed);
        controller.phase = Some(next);
    } else {
        frame_time::report(phase);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_all_selected_switches_and_keeps_launch_values_for_the_rest() {
        let schedule =
            Schedule::parse("PROBE_ONCE_A_FRAME=0, BAREMETAL_PLAIN_READS=1;60s").unwrap();
        let start = Instant::now();
        let a = schedule.next(None, start).unwrap();
        assert_eq!(a.number, 1);
        assert_eq!(
            schedule.label(schedule.overrides(a)),
            "BAREMETAL_PROBE_ONCE_A_FRAME=0,BAREMETAL_PLAIN_READS=1"
        );
        assert!(
            schedule
                .next(Some(a), start + Duration::from_secs(59))
                .is_none()
        );
        let b = schedule
            .next(Some(a), start + Duration::from_secs(62))
            .unwrap();
        assert_eq!(b.number, 2);
        assert_eq!(
            schedule.label(schedule.overrides(b)),
            "BAREMETAL_PROBE_ONCE_A_FRAME=1,BAREMETAL_PLAIN_READS=0"
        );
        assert!(
            schedule
                .next(Some(b), start + Duration::from_secs(120))
                .is_none()
        );
        let a2 = schedule
            .next(Some(b), start + Duration::from_secs(122))
            .unwrap();
        let b2 = schedule
            .next(Some(a2), start + Duration::from_secs(182))
            .unwrap();
        assert_eq!(schedule.overrides(a), schedule.overrides(a2));
        assert_eq!(schedule.overrides(b), schedule.overrides(b2));
        assert!(!Switch::resolve(
            schedule.overrides(a),
            Switch::ProbeOnce,
            true
        ));
        assert!(Switch::resolve(
            schedule.overrides(b),
            Switch::ProbeOnce,
            false
        ));
        for phase in [a, b, a2, b2] {
            for launch in [false, true] {
                let bits = schedule.overrides(phase);
                assert_eq!(
                    Switch::resolve(bits, Switch::TextureHelpers, launch),
                    launch
                );
                assert_eq!(Switch::resolve(0, Switch::PlainReads, launch), launch);
            }
        }
    }

    #[test]
    fn rejects_launch_only_malformed_and_duplicate_switches() {
        for spec in [
            "TEXTURE_WRITE_WATCH=1;60s",
            "DESCRIPTOR_BATCH_SYNC=1;60s",
            "AMBIENT_LIST_LOCAL=1;60s",
            "TIMER_COALESCE_PUMP=1;60s",
            "TIMER_FRAME_PUMP=1;60s",
            "NOT_A_SWITCH=1;60s",
            "TEXTURE_HELPERS=2;60s",
            "TEXTURE_HELPERS=1",
            "TEXTURE_HELPERS=1;5s",
            "TEXTURE_HELPERS=1,BAREMETAL_TEXTURE_HELPERS=0;60s",
        ] {
            assert!(Schedule::parse(spec).is_err(), "{spec}");
        }
    }

    #[test]
    fn file_arms_once_and_does_not_restart_the_clock_when_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("schedule");
        let mut controller = Controller {
            source: Source::File(path.clone()),
            phase: None,
            last_poll: None,
        };
        let start = Instant::now();
        controller.poll(start);
        assert!(matches!(controller.source, Source::File(_)));
        std::fs::write(&path, "TEXTURE_HELPERS=1;60s").unwrap();
        controller.poll(start);
        assert!(matches!(controller.source, Source::File(_)));
        controller.poll(start + Duration::from_secs(1));
        std::fs::write(path, "TEXTURE_HELPERS=0;60s").unwrap();
        controller.poll(start + Duration::from_secs(2));
        let Source::Schedule(schedule) = controller.source else {
            panic!("schedule not armed")
        };
        assert_eq!(schedule.a, Switch::TextureHelpers.bit());
    }
}
