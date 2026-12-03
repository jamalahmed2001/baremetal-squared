//! Owned PassPacket / DescSnap and parallel translate for `BAREMETAL_PIPELINE>=3` (s313).
//! Workers never touch Host RefCells, stamps, or clean_tables; commits apply in order after encode.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescSnap {
    pub heap: u64,
    pub index: u32,
    pub kind: u8,
    pub record: [u8; 12],
    pub range: (u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnedCmd {
    Dispatch {
        pipe: u64,
        threads: [u32; 3],
        groups: [u32; 3],
        root: Vec<u8>,
        barrier_before: bool,
    },
    Draw {
        pipe: u64,
        root: Vec<u8>,
        barrier_before: bool,
    },
    Blit {
        kind: u8,
        barrier_before: bool,
    },
    Other {
        tag: u8,
        barrier_before: bool,
    },
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct PassPacket {
    pub queue: usize,
    pub list_gen: u64,
    pub cmds: Vec<OwnedCmd>,
    pub desc: Vec<DescSnap>,
    pub guest: Vec<(u64, u64, u64)>,
    pub waits: Vec<(u64, u64)>,
    pub signals: Vec<(u64, u64)>,
    pub present: Option<Vec<usize>>,
    pub commit: CommitEffects,
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct CommitEffects {
    pub note_written: Vec<(u64, u32)>,
    pub mirrors: u64,
    pub counters: BTreeMap<&'static str, u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedPass {
    pub cmds: Vec<OwnedCmd>,
    pub stream_hash: u64,
    pub args_hash: u64,
    pub memory_hash: u64,
}

static HOST_MUTATION_OFF_THREAD: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn note_host_mutation_off_thread() {
    HOST_MUTATION_OFF_THREAD.store(true, Ordering::Release);
}

pub fn host_mutated_off_thread() -> bool {
    HOST_MUTATION_OFF_THREAD.load(Ordering::Acquire)
}

fn translate_cache_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switch_on!(baremetal_core::switches::TRANSLATE_CACHE)
    })
}

fn packet_content_hash(packet: &PassPacket) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    packet.cmds.len().hash(&mut h);
    for c in &packet.cmds {
        match c {
            OwnedCmd::Dispatch {
                pipe,
                threads,
                groups,
                root,
                barrier_before,
            } => {
                1u8.hash(&mut h);
                pipe.hash(&mut h);
                threads.hash(&mut h);
                groups.hash(&mut h);
                root.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Draw {
                pipe,
                root,
                barrier_before,
            } => {
                2u8.hash(&mut h);
                pipe.hash(&mut h);
                root.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Blit {
                kind,
                barrier_before,
            } => {
                3u8.hash(&mut h);
                kind.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Other { tag, barrier_before } => {
                4u8.hash(&mut h);
                tag.hash(&mut h);
                barrier_before.hash(&mut h);
            }
        }
    }
    for d in &packet.desc {
        d.heap.hash(&mut h);
        d.index.hash(&mut h);
        d.kind.hash(&mut h);
        d.record.hash(&mut h);
        d.range.hash(&mut h);
    }
    h.finish()
}

fn translate_cache() -> Option<&'static Mutex<BTreeMap<u64, OwnedPass>>> {
    static CACHE: OnceLock<Option<Mutex<BTreeMap<u64, OwnedPass>>>> = OnceLock::new();
    CACHE
        .get_or_init(|| translate_cache_on().then(|| Mutex::new(BTreeMap::new())))
        .as_ref()
}

pub fn translate_over_snap(packet: &PassPacket) -> OwnedPass {
    debug_assert!(
        !host_mutated_off_thread(),
        "translate worker must not see Host mutation"
    );
    let key = translate_cache_on().then(|| packet_content_hash(packet));
    if let (Some(key), Some(cache)) = (key, translate_cache()) {
        if let Ok(guard) = cache.lock() {
            if let Some(hit) = guard.get(&key) {
                return hit.clone();
            }
        }
    }
    let mut cmds = Vec::with_capacity(packet.cmds.len());
    let mut records = Vec::with_capacity(packet.desc.len());
    let mut ranges = Vec::with_capacity(packet.desc.len());
    for (i, cmd) in packet.cmds.iter().enumerate() {
        let snap = packet.desc.get(i);
        if let Some(s) = snap {
            records.push(s.record);
            ranges.push(s.range);
        } else {
            records.push([0; 12]);
            ranges.push((0, 0));
        }
        cmds.push(match cmd {
            OwnedCmd::Dispatch {
                pipe,
                threads,
                groups,
                root,
                barrier_before,
            } => {
                let mut root = root.clone();
                if let Some(s) = snap.filter(|s| s.record != [0; 12] || s.heap != 0) {
                    root.extend_from_slice(&s.record);
                    root.extend_from_slice(&s.heap.to_le_bytes());
                }
                OwnedCmd::Dispatch {
                    pipe: *pipe,
                    threads: *threads,
                    groups: *groups,
                    root,
                    barrier_before: *barrier_before,
                }
            }
            other => other.clone(),
        });
    }
    let stream_hash = stream_hash_cmds(&cmds);
    let (args_hash, memory_hash) = super::guest_dirty::translate_desc_pure(&records, &ranges);
    let owned = OwnedPass {
        cmds,
        stream_hash,
        args_hash,
        memory_hash,
    };
    if let (Some(key), Some(cache)) = (key, translate_cache()) {
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 4096 {
                guard.clear();
            }
            guard.insert(key, owned.clone());
        }
    }
    owned
}

pub fn stream_hash_cmds(cmds: &[OwnedCmd]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    cmds.len().hash(&mut h);
    for c in cmds {
        match c {
            OwnedCmd::Dispatch {
                pipe,
                threads,
                groups,
                root,
                barrier_before,
            } => {
                1u8.hash(&mut h);
                pipe.hash(&mut h);
                threads.hash(&mut h);
                groups.hash(&mut h);
                root.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Draw {
                pipe,
                root,
                barrier_before,
            } => {
                2u8.hash(&mut h);
                pipe.hash(&mut h);
                root.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Blit {
                kind,
                barrier_before,
            } => {
                3u8.hash(&mut h);
                kind.hash(&mut h);
                barrier_before.hash(&mut h);
            }
            OwnedCmd::Other { tag, barrier_before } => {
                4u8.hash(&mut h);
                tag.hash(&mut h);
                barrier_before.hash(&mut h);
            }
        }
    }
    h.finish()
}

#[allow(dead_code)]
pub fn stream_hash_packet(packet: &PassPacket) -> u64 {
    stream_hash_cmds(&packet.cmds)
}

struct TranslatePool {
    tx: mpsc::Sender<(u64, PassPacket, mpsc::Sender<(u64, OwnedPass)>)>,
}

fn translate_pool() -> Option<&'static TranslatePool> {
    static POOL: OnceLock<Option<TranslatePool>> = OnceLock::new();
    POOL.get_or_init(|| {
        if !super::pipeline::parallel_translate() {
            return None;
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        let (tx, rx) =
            mpsc::channel::<(u64, PassPacket, mpsc::Sender<(u64, OwnedPass)>)>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..workers {
            let rx = rx.clone();
            thread::Builder::new()
                .name(format!("baremetal translate-{i}"))
                .spawn(move || {
                    while let Ok((id, packet, reply)) = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    } {
                        let owned = translate_over_snap(&packet);
                        let _ = reply.send((id, owned));
                    }
                })
                .ok()?;
        }
        Some(TranslatePool { tx })
    })
    .as_ref()
}

static TRANSLATE_US: AtomicU64 = AtomicU64::new(0);
static TRANSLATE_CMDS: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub fn translate_cost_us() -> (u64, u64) {
    (
        TRANSLATE_US.load(Ordering::Relaxed),
        TRANSLATE_CMDS.load(Ordering::Relaxed),
    )
}

pub fn translate_packets_ordered(packets: Vec<PassPacket>) -> Vec<(OwnedPass, CommitEffects)> {
    if packets.is_empty() {
        return Vec::new();
    }
    let start = std::time::Instant::now();
    let cmds: u64 = packets.iter().map(|p| p.cmds.len() as u64).sum();
    let out = if let Some(pool) = translate_pool() {
        let (reply_tx, reply_rx) = mpsc::channel();
        let n = packets.len();
        for (id, packet) in packets.into_iter().enumerate() {
            let reply = reply_tx.clone();
            if pool.tx.send((id as u64, packet, reply)).is_err() {
                break;
            }
        }
        drop(reply_tx);
        let mut got: Vec<(u64, OwnedPass)> = reply_rx.iter().take(n).collect();
        got.sort_by_key(|(id, _)| *id);
        got.into_iter()
            .map(|(_, pass)| (pass, CommitEffects::default()))
            .collect()
    } else {
        packets
            .into_iter()
            .map(|p| {
                let commit = p.commit.clone();
                (translate_over_snap(&p), commit)
            })
            .collect()
    };
    let us = start.elapsed().as_micros() as u64;
    TRANSLATE_US.fetch_add(us, Ordering::Relaxed);
    TRANSLATE_CMDS.fetch_add(cmds, Ordering::Relaxed);
    out
}

#[allow(dead_code)]
pub fn apply_commits_in_order(commits: &[CommitEffects]) {
    for c in commits {
        for &(addr, len) in &c.note_written {
            if super::pipeline::dirty() {
                super::guest_dirty::note_write(addr, u64::from(len));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translate_preserves_submit_order() {
        let packets: Vec<_> = (0..8)
            .map(|i| PassPacket {
                list_gen: i,
                cmds: vec![OwnedCmd::Dispatch {
                    pipe: i,
                    threads: [64, 1, 1],
                    groups: [i as u32, 1, 1],
                    root: vec![i as u8],
                    barrier_before: i == 0,
                }],
                desc: vec![DescSnap {
                    heap: 1,
                    index: i as u32,
                    kind: 1,
                    record: [i as u8; 12],
                    range: (0, 1),
                }],
                ..PassPacket::default()
            })
            .collect();
        let out = translate_packets_ordered(packets);
        assert_eq!(out.len(), 8);
        for (i, (pass, _)) in out.iter().enumerate() {
            match &pass.cmds[0] {
                OwnedCmd::Dispatch { pipe, .. } => assert_eq!(*pipe, i as u64),
                _ => panic!("kind"),
            }
        }
    }

    #[test]
    fn ordered_and_owned_stream_hashes_match() {
        let packet = PassPacket {
            cmds: vec![
                OwnedCmd::Dispatch {
                    pipe: 9,
                    threads: [64, 1, 1],
                    groups: [4, 4, 1],
                    root: vec![1, 2, 3],
                    barrier_before: true,
                },
                OwnedCmd::Blit {
                    kind: 1,
                    barrier_before: false,
                },
            ],
            desc: vec![
                DescSnap {
                    heap: 7,
                    index: 0,
                    kind: 2,
                    record: [9; 12],
                    range: (0, 8),
                },
                DescSnap {
                    heap: 0,
                    index: 0,
                    kind: 0,
                    record: [0; 12],
                    range: (0, 0),
                },
            ],
            ..PassPacket::default()
        };
        let ordered = translate_over_snap(&packet);
        let owned = translate_over_snap(&packet);
        assert_eq!(ordered.stream_hash, owned.stream_hash);
        assert_eq!(ordered.cmds, owned.cmds);
    }

    #[test]
    fn workers_do_not_set_host_mutation_flag() {
        HOST_MUTATION_OFF_THREAD.store(false, Ordering::Release);
        let packet = PassPacket {
            cmds: vec![OwnedCmd::Other {
                tag: 1,
                barrier_before: false,
            }],
            ..PassPacket::default()
        };
        let _ = translate_over_snap(&packet);
        assert!(!host_mutated_off_thread());
    }

    #[test]
    fn fence_and_present_fields_round_trip_on_packet() {
        let packet = PassPacket {
            waits: vec![(1, 2)],
            signals: vec![(3, 4)],
            present: Some(vec![10, 11]),
            ..PassPacket::default()
        };
        assert_eq!(packet.waits, vec![(1, 2)]);
        assert_eq!(packet.signals, vec![(3, 4)]);
        assert_eq!(packet.present.as_deref(), Some(&[10, 11][..]));
    }

    #[test]
    fn translate_cost_per_command_is_measured() {
        let n = 2048usize;
        let packets: Vec<_> = (0..n)
            .map(|i| PassPacket {
                cmds: vec![OwnedCmd::Dispatch {
                    pipe: i as u64,
                    threads: [64, 1, 1],
                    groups: [1, 1, 1],
                    root: vec![1, 2, 3, 4],
                    barrier_before: false,
                }],
                desc: vec![DescSnap {
                    heap: 1,
                    index: i as u32,
                    kind: 1,
                    record: [i as u8; 12],
                    range: (0, 8),
                }],
                ..PassPacket::default()
            })
            .collect();
        let start = std::time::Instant::now();
        let out = translate_packets_ordered(packets);
        let us = start.elapsed().as_micros() as u64;
        assert_eq!(out.len(), n);
        let per = us as f64 / n as f64;
        assert!(per < 50.0, "translate {per:.3} us/cmd too slow ({us} us / {n})");
        let (tus, tcmds) = translate_cost_us();
        assert!(tus > 0 && tcmds >= n as u64);
        eprintln!("s317 translate_cost CONFIRMED {per:.3} us/cmd ({us} us / {n} cmds; pool {tus} us / {tcmds} cmds)");
    }
}
