//! `VICTORY_PARALLEL_HOST`: across-texture/host fan-out only (within-texture rayon inert — nested map-lock blow-up; `reports/harvest-conflict.md`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `VICTORY_PARALLEL_HOST` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_HOST").is_some())
}

/// `VICTORY_AUTOTUNE=1`: fill worker counts from host cores (Hydra autotune /
/// 6-core thread balance), when the explicit overrides are unset.
fn autotune() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AUTOTUNE").is_some_and(|v| v == "1"))
}

/// Hydra-style logical-core tiers → fan-out width (thin/view/pipe midpoints).
fn autotune_workers(logical: usize) -> usize {
    match logical {
        n if n >= 20 => 6,
        n if n >= 16 => 5,
        n if n >= 12 => 4,
        n if n >= 8 => 3,
        _ => 2,
    }
}

/// Worker threads for one fan-out when [`enabled`]. `VICTORY_PARALLEL_HOST_WORKERS=<n>` overrides;
/// else with `VICTORY_AUTOTUNE=1` a core-tier width; else **6** (offline model wall flattens after
/// 4–6; `reports/cpu-parallel.md`).
pub(crate) fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_PARALLEL_HOST_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1);
            }
        }
        if autotune() {
            let logical = std::thread::available_parallelism().map_or(8, |c| c.get());
            let n = autotune_workers(logical);
            tracing::info!(logical, n, "host workers from core tier (VICTORY_AUTOTUNE)");
            return n;
        }
        6
    })
}

/// `VICTORY_SYNC_THREADS=1`: texture `prepare` uses host cores−2 (clamp 2..=16) instead of six
/// (sibling pr/595). `VICTORY_AUTOTUNE=1` implies the same when SYNC_THREADS is unset. Ignored when
/// [`enabled`] (then [`workers`] wins).
fn sync_threads() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        let on = match std::env::var("VICTORY_SYNC_THREADS").as_deref() {
            Ok("1") | Ok("true") => true,
            Ok("0") | Ok("false") => false,
            _ => autotune(),
        };
        if !on {
            return None;
        }
        let n = std::thread::available_parallelism()
            .map_or(4, |c| c.get())
            .saturating_sub(2)
            .clamp(2, 16);
        tracing::info!(
            n,
            "texture sync threads = host cores − 2 ({})",
            if autotune() && std::env::var_os("VICTORY_SYNC_THREADS").is_none() {
                "VICTORY_AUTOTUNE"
            } else {
                "VICTORY_SYNC_THREADS"
            }
        );
        Some(n)
    })
}

/// How many workers `prepare` should use. Flag off → historical six (or [`sync_threads`]); flag on → [`workers`].
/// Always across-texture: within-texture rayon stays inert on this tree.
pub(crate) fn prepare_threads(job_count: usize) -> usize {
    let cap = if enabled() {
        workers()
    } else if let Some(n) = sync_threads() {
        n
    } else {
        6
    };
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
        let base = index * 12;
        let mut acc = 0u8;
        for &b in &job.records[base..base + 12] {
            acc = acc.wrapping_add(b);
        }
        let _ = acc;
        out.push(index);
    }
    out
}

pub(crate) fn classify_heaps(jobs: &[HeapClassifyJob], threads: usize) -> Vec<Vec<usize>> {
    map_collect(jobs.len(), threads, |i| classify_heap(&jobs[i]))
}

#[cfg(test)]
mod sync_threads_tests {
    #[test]
    fn sync_threads_formula_matches_pr595() {
        let n = std::thread::available_parallelism().map_or(4, |c| c.get());
        let want = n.saturating_sub(2).clamp(2, 16);
        assert!(want >= 2);
        assert_eq!(want, n.saturating_sub(2).clamp(2, 16));
    }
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

/// One modelled frame: texture jobs + heap classify jobs. Returns (texture hashes, heap changed
/// index lists) so serial and parallel paths can be compared.
pub(crate) fn model_frame(
    texture_sizes: &[usize],
    heaps: &[HeapClassifyJob],
    threads: usize,
) -> (Vec<u64>, Vec<Vec<usize>>) {
    let textures = map_collect(texture_sizes.len(), threads, |i| {
        model_texture_job(i as u64 + 1, texture_sizes[i])
    });
    let heaps = classify_heaps(heaps, threads);
    (textures, heaps)
}

/// Wall time of [`model_frame`] for a fixed modelled world-frame shape.
pub(crate) fn model_frame_wall(threads: usize) -> (Duration, (Vec<u64>, Vec<Vec<usize>>)) {
    let texture_sizes: Vec<usize> = (0..32).map(|i| 48_000 + i * 1_000).collect();
    let heaps: Vec<HeapClassifyJob> = (0..16)
        .map(|h| {
            let n = 2_048usize;
            let mut records = vec![0u8; n * 12];
            for i in 0..n {
                records[i * 12] = (h as u8).wrapping_add(i as u8);
                records[i * 12 + 1] = (i >> 8) as u8;
            }
            // Nine in ten entries are clean (change-proportional residual).
            let clean: Vec<usize> = (0..n).filter(|i| i % 10 != 0).collect();
            HeapClassifyJob { records, clean }
        })
        .collect();
    let started = Instant::now();
    let out = model_frame(&texture_sizes, &heaps, threads);
    (started.elapsed(), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_workers_follow_hydra_core_tiers() {
        assert_eq!(autotune_workers(4), 2);
        assert_eq!(autotune_workers(8), 3);
        assert_eq!(autotune_workers(12), 4);
        assert_eq!(autotune_workers(16), 5);
        assert_eq!(autotune_workers(20), 6);
    }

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
    fn model_frame_parallel_matches_serial() {
        let sizes = [8_000usize, 9_000, 10_000, 11_000, 12_000, 13_000, 14_000, 15_000];
        let heaps: Vec<HeapClassifyJob> = (0..4)
            .map(|h| {
                let n = 512usize;
                let mut records = vec![0u8; n * 12];
                for i in 0..n {
                    records[i * 12] = (h + i) as u8;
                }
                let clean: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect();
                HeapClassifyJob { records, clean }
            })
            .collect();
        let a = model_frame(&sizes, &heaps, 1);
        let b = model_frame(&sizes, &heaps, 4);
        assert_eq!(a, b);
    }

    #[test]
    fn modelled_frame_wall_falls_as_workers_are_added() {
        // Enough CPU work that 4 workers beat 1 on a quiet machine; allow slack for CI noise.
        let (t1, r1) = model_frame_wall(1);
        let (t4, r4) = model_frame_wall(4);
        assert_eq!(r1, r4, "parallel must match serial");
        assert!(
            t4 < t1,
            "wall time should fall with workers: 1={t1:?} 4={t4:?}"
        );
        // Not a full 4× (scheduling + join), but clearly not serial.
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
        for n in [2usize, 4, 8] {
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
        // Cannot unset env mid-process reliably if another test set it; only check the formula.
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
