//! Prepare immutable command payloads on helpers. The submitter materializes backend
//! handles and gives the finished segments to the same ordered queue as the reference path.
pub(super) mod bake;

use super::glue::MetalList;
use super::list::{Cmd, NativeList, Root};
use super::title::Wait;
use crate::object::This;
use baremetal_metal::frame_time::{self, Metric, Timer};
use baremetal_metal::metal::Metal;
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
    let launch =
        *MODE.get_or_init(
            || match baremetal_core::switches::PACKET_PREP.var().as_deref() {
                Ok("check") => Mode::Check,
                Ok("1") => Mode::On,
                _ => Mode::Off,
            },
        );
    if launch == Mode::Check {
        launch
    } else if super::ab::Switch::PacketPrep.enabled(launch == Mode::On) {
        Mode::On
    } else {
        Mode::Off
    }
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
        Cmd::Dispatch { root, .. } | Cmd::Ambient { root, .. } => Some((root, None)),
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
                Some(Root::Table(..)) => Some(Argument::Table),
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
                    (Some(Argument::Table), Some(Root::Table(..))) => true,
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

fn segments(list: &MetalList) -> impl Iterator<Item = (&NativeList<Metal>, &[Wait])> {
    list.done
        .iter()
        .map(|(record, waits)| (record, waits.as_slice()))
        .chain([(&list.list, list.waits_slice())])
}

impl Packet {
    fn capture(list: &MetalList, mode: Mode) -> Option<Self> {
        if list.fast.has_packet_commands() {
            return None;
        }
        let segments: Vec<Vec<_>> = segments(list)
            .map(|(record, _)| record.cmds.iter().map(Payload::capture).collect())
            .collect();
        segments
            .iter()
            .flatten()
            .any(Option::is_some)
            .then_some(Self {
                mode,
                epoch: list.packet_epoch,
                segments,
            })
    }

    /// The list mutex excludes edits during both capture and materialization. Only append, wait
    /// splitting, and Reset change a list's recordings. Check lengths and the Reset epoch before
    /// consuming the packet, including when a list moved to the warm recorder.
    pub(super) fn build(self, list: &MetalList) -> Option<Segments> {
        if list.fast.has_packet_commands()
            || self.epoch != list.packet_epoch
            || self.segments.len() != list.done.len() + 1
            || self
                .segments
                .iter()
                .zip(segments(list))
                .any(|(payloads, (record, _))| payloads.len() != record.cmds.len())
        {
            return None;
        }
        if self.mode == Mode::Check {
            let mut compared = 0;
            let mut differences = 0;
            for (payloads, (record, _)) in self.segments.iter().zip(segments(list)) {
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
            .zip(segments(list))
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
        frame_time::count(Metric::Cmds, commands);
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

/// Called within synchronous ExecuteCommandLists and its submission-order guard. The caller
/// holds every list live through the helper join. Helpers borrow one list under its own
/// mutex and copy scalar payloads only. Handle retention still runs under TITLE.
pub(super) fn prepare(lists: &[This]) -> Option<Vec<Option<Packet>>> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let _time = Timer::new(Metric::Prep);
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
    if lists.len() < 2 || !super::textures::helpers::run(&work) {
        work();
    }
    Some(
        packets
            .into_iter()
            .map(|packet| packet.into_inner().flatten())
            .collect(),
    )
}


/// Submit-thread path: recordings are already owned exclusively (no list mutex, no TITLE).
pub(super) fn prepare_owned(lists: &[&MetalList]) -> Option<Vec<Option<Packet>>> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let _time = Timer::new(Metric::Prep);
    Some(lists.iter().map(|list| Packet::capture(list, mode)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_preserves_wait_split_barrier_order_and_rejects_reset() {
        let mut list = MetalList::default();
        let roots = vec![
            Some(Root::Constants(vec![1, 7])),
            None,
            Some(Root::View(53)),
        ];
        let ambient = Cmd::Ambient {
            request: super::super::ambient::Request {
                stage: baremetal_backend::resources::AmbientStage::Alpha,
                output: None,
                depth: None,
                constants: baremetal_backend::resources::AmbientConstants::VolumeScale([0]),
            },
            root: roots,
            sky: None,
        };
        let wait = Wait {
            address: 20,
            bytes: 4,
            comparison: 0,
            reference: 1,
            mask: u64::MAX,
        };
        let record = |list: &mut MetalList| {
            list.list.cmds.push(ambient.clone());
            list.list.barrier();
            list.wait(wait);
            list.list.fill(21, 1, 2);
        };
        record(&mut list);
        let packet = Packet::capture(&list, Mode::On).unwrap();
        let old = Packet::capture(&list, Mode::On).unwrap();
        let prepared = packet.build(&list).unwrap();
        assert_eq!(prepared.len(), 2);
        assert!(prepared[0].1.is_empty());
        assert_eq!(prepared[1].1[0].address, 20);
        let [Cmd::Ambient { root, .. }, Cmd::Barrier] = &prepared[0].0.cmds[..] else {
            panic!("wrong command order");
        };
        assert!(matches!(&root[0], Some(Root::Constants(words)) if *words == [1, 7]));
        assert!(matches!(root[2], Some(Root::View(53))));
        assert!(matches!(prepared[1].0.cmds[0], Cmd::Fill { .. }));
        let _ = list.retire_recording();
        record(&mut list);
        assert!(old.build(&list).is_none());
    }
}
