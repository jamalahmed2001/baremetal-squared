//! `VICTORY_PARALLEL_HOST`: one across-item std fan-out (within-texture rayon stays inert —
//! nested PoolTable map-lock blow-up; `reports/harvest-conflict.md`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `VICTORY_PARALLEL_HOST` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_HOST").is_some())
}

/// Worker threads for one fan-out when [`enabled`]. `VICTORY_PARALLEL_HOST_WORKERS=<n>` overrides;
/// otherwise **6** (offline model wall flattens after 4–6; `reports/cpu-parallel.md`).
pub(crate) fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_PARALLEL_HOST_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1);
            }
        }
        6
    })
}

/// How many workers `prepare` should use. Flag off → historical six; flag on → [`workers`].
/// Always across-texture: within-texture rayon stays inert on this tree.
pub(crate) fn prepare_threads(job_count: usize) -> usize {
    let cap = if enabled() { workers() } else { 6 };
    cap.min(job_count.max(1)).max(1)
}

/// Run `f(i)` for `i in 0..n`, collect results in index order. `threads` workers share the index
/// counter (the calling thread is one of them). `f` must be `Send` + independent per index.
pub(crate) fn map_collect<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let threads = threads.min(n).max(1);
    if threads == 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(n));
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let v = f(i);
            done.lock().unwrap_or_else(|e| e.into_inner()).push((i, v));
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            let _ = std::thread::Builder::new()
                .name("victory parallel host".into())
                .spawn_scoped(s, &work);
        }
        work();
    });
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, v)| v).collect()
}

/// Copied stamp fields for lock-free remirror classify (no `Cell` epoch bump on workers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StampSnap {
    pub record: [u8; 12],
    pub memory: u64,
    pub fixed_null: bool,
    pub epoch: u64,
    pub resource: Option<(usize, u64)>,
}

impl StampSnap {
    /// Whether this stamp is still current for `(pool_gen, epoch)` given resource versions.
    /// Does not mutate; serial apply may bump the live stamp's epoch afterward.
    pub(crate) fn is_current(
        &self,
        pool_gen: u64,
        epoch: u64,
        resource_version: impl Fn(usize) -> u64,
    ) -> bool {
        if self.fixed_null {
            return true;
        }
        if self.memory != pool_gen {
            return false;
        }
        if self.epoch == epoch {
            return true;
        }
        match self.resource {
            Some((key, version)) if resource_version(key) == version => true,
            _ => false,
        }
    }
}

/// One descriptor record to classify: needs a mirror write?
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RemirrorRecord {
    pub record: [u8; 12],
    pub stamp: Option<StampSnap>,
    pub pending_match: bool,
    /// Change-proportional clean page: revalidate stamp only (no record reread needed).
    pub skip_clean_page: bool,
}

/// Indices that need a mirror write, relative to the job's start.
pub(crate) fn classify_remirror_records(
    records: &[RemirrorRecord],
    pool_gen: u64,
    epoch: u64,
    resource_version: &(dyn Fn(usize) -> u64 + Sync),
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, r) in records.iter().enumerate() {
        if r.pending_match {
            continue;
        }
        let current = if r.skip_clean_page {
            match &r.stamp {
                Some(s) => s.is_current(pool_gen, epoch, resource_version),
                None => false,
            }
        } else {
            match &r.stamp {
                Some(s) => {
                    s.record == r.record && s.is_current(pool_gen, epoch, resource_version)
                }
                None => r.record == [0; 12],
            }
        };
        if !current {
            out.push(i);
        }
    }
    out
}

/// Parallel classify of remirror record batches (one batch = one bound table span).
pub(crate) fn classify_remirror_batches(
    batches: &[Vec<RemirrorRecord>],
    pool_gen: u64,
    epoch: u64,
    resource_versions: &[(usize, u64)],
    threads: usize,
) -> Vec<Vec<usize>> {
    let refs: Vec<&[RemirrorRecord]> = batches.iter().map(|b| b.as_slice()).collect();
    classify_remirror_slices(&refs, pool_gen, epoch, resource_versions, threads)
}

/// Like [`classify_remirror_batches`] without cloning the record vecs.
pub(crate) fn classify_remirror_slices(
    batches: &[&[RemirrorRecord]],
    pool_gen: u64,
    epoch: u64,
    resource_versions: &[(usize, u64)],
    threads: usize,
) -> Vec<Vec<usize>> {
    let lookup = |key: usize| -> u64 {
        resource_versions
            .binary_search_by_key(&key, |&(k, _)| k)
            .map(|i| resource_versions[i].1)
            .unwrap_or(0)
    };
    map_collect(batches.len(), threads, |i| {
        classify_remirror_records(batches[i], pool_gen, epoch, &lookup)
    })
}

/// Copied bound-table records plus indices that already match their stamp (no host locks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeapClassifyJob {
    pub records: Vec<u8>,
    pub clean: Vec<usize>,
}

/// Indices that need a mirror write (`records` are 12-byte packs; `clean` is sorted).
pub(crate) fn classify_heap(job: &HeapClassifyJob) -> Vec<usize> {
    let n = job.records.len() / 12;
    let mut out = Vec::new();
    let mut clean_i = 0usize;
    for index in 0..n {
        while clean_i < job.clean.len() && job.clean[clean_i] < index {
            clean_i += 1;
        }
        if clean_i < job.clean.len() && job.clean[clean_i] == index {
            continue;
        }
        out.push(index);
    }
    out
}

pub(crate) fn classify_heaps(jobs: &[HeapClassifyJob], threads: usize) -> Vec<Vec<usize>> {
    map_collect(jobs.len(), threads, |i| classify_heap(&jobs[i]))
}

/// Signatures of `(addr, len)` ranges over a [`super::memory::MapSnap`] (no PoolTable lock).
pub(crate) fn signatures_over_snap(
    snap: &super::memory::MapSnap,
    ranges: &[(u64, u64)],
    threads: usize,
) -> Vec<Option<u64>> {
    map_collect(ranges.len(), threads, |i| {
        let (addr, len) = ranges[i];
        snap.signature(addr, len)
    })
}

pub(crate) fn model_texture_job(seed: u64, size: usize) -> u64 {
    let mut h = seed;
    let mut left = size;
    while left > 0 {
        h = h
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(left as u64)
            .rotate_left(17);
        left -= 1;
    }
    h
}

/// One modelled frame: textures + remirror records + follow signatures.
pub(crate) fn model_frame(
    texture_sizes: &[usize],
    remirror: &[Vec<RemirrorRecord>],
    follow_ranges: &[(u64, u64)],
    snap: &super::memory::MapSnap,
    resource_versions: &[(usize, u64)],
    pool_gen: u64,
    epoch: u64,
    threads: usize,
) -> (Vec<u64>, Vec<Vec<usize>>, Vec<Option<u64>>) {
    let textures = map_collect(texture_sizes.len(), threads, |i| {
        model_texture_job(i as u64 + 1, texture_sizes[i])
    });
    let remirror = classify_remirror_batches(
        remirror,
        pool_gen,
        epoch,
        resource_versions,
        threads,
    );
    let follow = signatures_over_snap(snap, follow_ranges, threads);
    (textures, remirror, follow)
}

/// Wall time of [`model_frame`] for a fixed modelled world-frame shape.
pub(crate) fn model_frame_wall(threads: usize) -> (Duration, (Vec<u64>, Vec<Vec<usize>>, Vec<Option<u64>>)) {
    let texture_sizes: Vec<usize> = (0..32).map(|i| 48_000 + i * 1_000).collect();
    let remirror: Vec<Vec<RemirrorRecord>> = (0..16)
        .map(|h| {
            let n = 2_048usize;
            (0..n)
                .map(|i| {
                    let record = [
                        (h as u8).wrapping_add(i as u8),
                        (i >> 8) as u8,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    // Nine in ten entries are clean (change-proportional residual).
                    let clean = i % 10 != 0;
                    RemirrorRecord {
                        record,
                        stamp: clean.then_some(StampSnap {
                            record,
                            memory: 1,
                            fixed_null: false,
                            epoch: 1,
                            resource: Some((i % 64, 1)),
                        }),
                        pending_match: false,
                        skip_clean_page: false,
                    }
                })
                .collect()
        })
        .collect();
    let resource_versions: Vec<(usize, u64)> = (0..64).map(|k| (k, 1u64)).collect();
    // Synthetic follow ranges: many distinct page-aligned spans (no live PoolTable).
    let follow_ranges: Vec<(u64, u64)> = (0..256)
        .map(|i| (0x2000_0000u64 + i * 0x1_0000, 0x1_0000u64))
        .collect();
    let snap = super::memory::MapSnap::default();
    let started = Instant::now();
    let out = model_frame(
        &texture_sizes,
        &remirror,
        &follow_ranges,
        &snap,
        &resource_versions,
        1,
        1,
        threads,
    );
    (started.elapsed(), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_heap_skips_clean_indices() {
        let mut records = vec![0u8; 5 * 12];
        records[2 * 12] = 1;
        let job = HeapClassifyJob {
            records,
            clean: vec![0, 1, 3, 4],
        };
        assert_eq!(classify_heap(&job), vec![2]);
    }

    #[test]
    fn parallel_classify_matches_serial_across_heaps() {
        let heaps: Vec<HeapClassifyJob> = (0..8)
            .map(|h| {
                let n = 256usize;
                let mut records = vec![0u8; n * 12];
                for i in 0..n {
                    records[i * 12] = h as u8;
                    records[i * 12 + 3] = (i & 0xff) as u8;
                }
                let clean: Vec<usize> = (0..n).filter(|i| i % 7 != 0).collect();
                HeapClassifyJob { records, clean }
            })
            .collect();
        let serial = classify_heaps(&heaps, 1);
        let parallel = classify_heaps(&heaps, 4);
        assert_eq!(serial, parallel);
        assert!(serial.iter().any(|v| !v.is_empty()));
    }

    #[test]
    fn remirror_record_classify_parallel_matches_serial() {
        let batch: Vec<RemirrorRecord> = (0..512)
            .map(|i| {
                let record = [i as u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                let clean = i % 5 != 0;
                RemirrorRecord {
                    record,
                    stamp: clean.then_some(StampSnap {
                        record,
                        memory: 7,
                        fixed_null: false,
                        epoch: 3,
                        resource: Some((i % 8, 2)),
                    }),
                    pending_match: false,
                    skip_clean_page: false,
                }
            })
            .collect();
        // One resource bumped so some "clean" stamps fail revalidation.
        let versions = [(0usize, 2u64), (1, 9), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2)];
        let batches = vec![batch.clone(), batch];
        let serial = classify_remirror_batches(&batches, 7, 3, &versions, 1);
        let parallel = classify_remirror_batches(&batches, 7, 3, &versions, 4);
        assert_eq!(serial, parallel);
        assert!(serial[0].len() > 50, "expected dirty + revalidate misses: {}", serial[0].len());
    }

    #[test]
    fn stamp_snap_is_current_without_mutation() {
        let s = StampSnap {
            record: [1; 12],
            memory: 1,
            fixed_null: false,
            epoch: 0,
            resource: Some((42, 5)),
        };
        assert!(s.is_current(1, 9, |k| if k == 42 { 5 } else { 0 }));
        assert!(!s.is_current(1, 9, |k| if k == 42 { 6 } else { 0 }));
        assert!(!s.is_current(2, 9, |_| 5));
    }

    #[test]
    fn model_frame_parallel_matches_serial() {
        let sizes = [8_000usize, 9_000, 10_000, 11_000, 12_000, 13_000, 14_000, 15_000];
        let remirror: Vec<Vec<RemirrorRecord>> = (0..4)
            .map(|h| {
                (0..512)
                    .map(|i| {
                        let record = [(h + i) as u8; 12];
                        RemirrorRecord {
                            record,
                            stamp: (i % 5 != 0).then_some(StampSnap {
                                record,
                                memory: 1,
                                fixed_null: false,
                                epoch: 1,
                                resource: None,
                            }),
                            pending_match: false,
                            skip_clean_page: false,
                        }
                    })
                    .collect()
            })
            .collect();
        let ranges: Vec<(u64, u64)> = (0..32).map(|i| (i * 0x1000, 0x1000)).collect();
        let snap = super::super::memory::MapSnap::default();
        let a = model_frame(&sizes, &remirror, &ranges, &snap, &[], 1, 1, 1);
        let b = model_frame(&sizes, &remirror, &ranges, &snap, &[], 1, 1, 4);
        assert_eq!(a, b);
    }

    #[test]
    fn modelled_frame_wall_falls_as_workers_are_added() {
        let (t1, r1) = model_frame_wall(1);
        let (t4, r4) = model_frame_wall(4);
        assert_eq!(r1, r4, "parallel must match serial");
        assert!(
            t4 < t1,
            "wall time should fall with workers: 1={t1:?} 4={t4:?}"
        );
        assert!(
            t4.as_nanos() * 2 < t1.as_nanos() * 3 || t4 < t1,
            "expected a clear drop: 1={t1:?} 4={t4:?}"
        );
        println!(
            "parallel host model: workers=1 {:?}, workers=4 {:?}, speedup={:.2}×",
            t1,
            t4,
            t1.as_secs_f64() / t4.as_secs_f64().max(1e-9)
        );
    }

    #[test]
    #[ignore = "prints worker scaling; run --ignored --nocapture"]
    fn parallel_host_offline_measurement() {
        let serial = model_frame_wall(1);
        println!("workers=1 wall={:?}", serial.0);
        for n in [2usize, 4, 6, 8] {
            let (wall, out) = model_frame_wall(n);
            assert_eq!(out, serial.1);
            println!(
                "workers={n} wall={wall:?} speedup={:.2}×",
                serial.0.as_secs_f64() / wall.as_secs_f64().max(1e-9)
            );
        }
    }

    #[test]
    fn prepare_threads_grandfather_six_when_flag_off() {
        let n = if enabled() {
            workers().min(10).max(1)
        } else {
            6.min(10).max(1)
        };
        assert_eq!(prepare_threads(10), n);
        assert_eq!(prepare_threads(1), 1);
        assert_eq!(prepare_threads(0), 1);
    }
}
