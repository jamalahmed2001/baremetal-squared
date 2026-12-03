//! Prepare immutable command payloads off the title lock (`VICTORY_PACKET_PREP`).
//! Check mode compares with the ordered path. Ported from BareMetalVI PACKET_PREP (#609).

use super::glue::MetalList;
use super::list::{Cmd, NativeList, Root};
use super::title::Wait;
use crate::object::This;
use victory_metal::frame_time::{self, Metric, Timer};
use victory_metal::metal::Metal;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

type VertexBindings = Vec<(usize, u64, u32)>;
type Recorded<'a> = (&'a [Option<Root<Metal>>], Option<&'a VertexBindings>);
type Segments = Vec<(NativeList<Metal>, Vec<Wait>)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Check,
    On,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PACKET_PREP").ok().as_deref() {
        Some("check") => Mode::Check,
        Some("1") => Mode::On,
        _ => Mode::Off,
    })
}

enum Argument {
    Constants(Vec<u32>),
    View(u64),
    Table,
}

struct Payload {
    roots: Vec<Option<Argument>>,
    vertex: Option<VertexBindings>,
}

fn recorded(cmd: &Cmd<Metal>) -> Option<Recorded<'_>> {
    match cmd {
        Cmd::Draw { root, vertex, .. } => Some((root, Some(vertex))),
        Cmd::Dispatch { root, .. } => Some((root, None)),
        _ => None,
    }
}

impl Payload {
    fn capture(command: &Cmd<Metal>) -> Option<Self> {
        let (root, vertex) = recorded(command)?;
        let roots = root
            .iter()
            .map(|entry| match entry {
                None => None,
                Some(Root::Constants(words)) => Some(Argument::Constants(words.clone())),
                Some(Root::View(address)) => Some(Argument::View(*address)),
                Some(Root::Table(..)) | Some(Root::PendingTable(_)) => Some(Argument::Table),
            })
            .collect();
        Some(Self {
            roots,
            vertex: vertex.cloned(),
        })
    }

    fn materialize(self, command: &Cmd<Metal>) -> Cmd<Metal> {
        let (live, _) = recorded(command).expect("validated command kind");
        let roots = self
            .roots
            .into_iter()
            .zip(live)
            .map(|(entry, live)| match entry {
                None => None,
                Some(Argument::Constants(words)) => Some(Root::Constants(words)),
                Some(Argument::View(address)) => Some(Root::View(address)),
                Some(Argument::Table) => live.clone(),
            })
            .collect();
        command.clone_with_payload(Some(roots), self.vertex)
    }

    fn matches(&self, command: &Cmd<Metal>) -> bool {
        let Some((root, vertex)) = recorded(command) else {
            return false;
        };
        self.vertex.as_ref() == vertex
            && self.roots.len() == root.len()
            && self.roots.iter().zip(root).all(|(candidate, expected)| {
                match (candidate, expected) {
                    (None, None) => true,
                    (Some(Argument::Constants(a)), Some(Root::Constants(b))) => a == b,
                    (Some(Argument::View(a)), Some(Root::View(b))) => a == b,
                    (Some(Argument::Table), Some(Root::Table(..)) | Some(Root::PendingTable(_))) => {
                        true
                    }
                    _ => false,
                }
            })
    }
}

pub(super) struct Packet {
    mode: Mode,
    epoch: u64,
    segments: Vec<Vec<Option<Payload>>>,
}

fn segment_pairs(list: &MetalList) -> impl Iterator<Item = (&NativeList<Metal>, &[Wait])> {
    list.packet_done()
        .iter()
        .map(|(record, waits)| (record, waits.as_slice()))
        .chain([(list.packet_open(), list.packet_waits())])
}

impl Packet {
    fn capture(list: &MetalList, mode: Mode) -> Option<Self> {
        let segments: Vec<Vec<_>> = segment_pairs(list)
            .map(|(record, _)| record.cmds.iter().map(Payload::capture).collect())
            .collect();
        segments
            .iter()
            .flatten()
            .any(Option::is_some)
            .then_some(Self {
                mode,
                epoch: list.packet_epoch(),
                segments,
            })
    }

    /// List mutex excludes edits during capture and materialization.
    pub(super) fn build(self, list: &MetalList) -> Option<Segments> {
        if self.epoch != list.packet_epoch()
            || self.segments.len() != list.packet_done().len() + 1
            || self
                .segments
                .iter()
                .zip(segment_pairs(list))
                .any(|(payloads, (record, _))| payloads.len() != record.cmds.len())
        {
            return None;
        }
        if self.mode == Mode::Check {
            let mut compared = 0;
            let mut differences = 0;
            for (payloads, (record, _)) in self.segments.iter().zip(segment_pairs(list)) {
                for (payload, command) in payloads.iter().zip(&record.cmds) {
                    if let Some(payload) = payload {
                        compared += 1;
                        differences += usize::from(!payload.matches(command));
                    }
                }
            }
            report(compared, differences);
            return None;
        }

        let mut commands = 0;
        let prepared = self
            .segments
            .into_iter()
            .zip(segment_pairs(list))
            .map(|(payloads, (record, waits))| {
                let mut payloads = payloads.into_iter();
                let list = record.snapshot_using(|command| match payloads.next().flatten() {
                    Some(payload) => {
                        commands += 1;
                        payload.materialize(command)
                    }
                    None => command.clone(),
                });
                (list, waits.to_vec())
            })
            .collect();
        frame_time::count(Metric::PacketCommands, commands);
        Some(prepared)
    }
}

fn report(compared: usize, differences: usize) {
    static COMPARED: AtomicU64 = AtomicU64::new(0);
    static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
    let differences_total =
        DIFFERENCES.fetch_add(differences as u64, Ordering::Relaxed) + differences as u64;
    let previous = COMPARED.fetch_add(compared as u64, Ordering::Relaxed);
    let compared = previous + compared as u64;
    if previous == 0 || previous / 1024 != compared / 1024 || differences > 0 {
        tracing::info!(
            compared,
            differences = differences_total,
            "packet preparation check"
        );
    }
}

/// Called within synchronous ExecuteCommandLists. Helpers copy scalar payloads only.
pub(super) fn prepare(lists: &[This]) -> Option<Vec<Option<Packet>>> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let _time = Timer::new(Metric::PacketPrep);
    let lists: Vec<_> = lists
        .iter()
        .copied()
        .filter(|list| !list.is_null())
        .map(|list| list as usize)
        .collect();
    let packets: Vec<OnceLock<Option<Packet>>> =
        (0..lists.len()).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(&list) = lists.get(index) else { break };
            let list = crate::list::native(list as This)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let _ = packets[index].set(Packet::capture(&list, mode));
        }
    };
    // No texture helper pool in this tree: prepare on the submitter thread.
    work();
    Some(
        packets
            .into_iter()
            .map(|packet| packet.into_inner().flatten())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_is_off_by_default() {
        assert!(prepare(&[]).is_none());
    }

    #[test]
    fn fill_only_list_is_not_captured() {
        let mut list = MetalList::default();
        list.list.fill(21, 1, 2);
        assert!(Packet::capture(&list, Mode::On).is_none());
    }

    #[test]
    fn retire_recording_bumps_the_packet_epoch() {
        let mut list = MetalList::default();
        let before = list.packet_epoch();
        let _ = list.retire_recording();
        assert_ne!(list.packet_epoch(), before);
    }
}
