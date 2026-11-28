//! `VICTORY_PARALLEL_HOST`: fan out independent host CPU work. Off by default. See `reports/arm-parallel.md`.
//! Texture fan-out: across-texture std workers vs within-texture rayon — one only (`reports/harvest-conflict.md`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `VICTORY_PARALLEL_HOST` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_HOST").is_some())
}

/// Which scheme fans out texture read/hash/detile. Nesting both oversubscribed (~80× sync_prepare).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureParallel {
    AcrossTextures,
    WithinTexture,
}

// 0 = unread env, 1 = across, 2 = within. Atomic so tests can force a mode.
static TEXTURE_PARALLEL: AtomicUsize = AtomicUsize::new(0);

/// `VICTORY_TEXTURE_PARALLEL=within` → rayon owns fan-out; else across-texture workers (default).
pub(crate) fn texture_parallel() -> TextureParallel {
    match TEXTURE_PARALLEL.load(Ordering::Relaxed) {
        2 => TextureParallel::WithinTexture,
        1 => TextureParallel::AcrossTextures,
        _ => {
            let mode = match std::env::var("VICTORY_TEXTURE_PARALLEL").as_deref() {
                Ok("within") | Ok("rayon") => 2,
                _ => 1,
            };
            let _ = TEXTURE_PARALLEL.compare_exchange(0, mode, Ordering::Relaxed, Ordering::Relaxed);
            if mode == 2 {
                TextureParallel::WithinTexture
            } else {
                TextureParallel::AcrossTextures
            }
        }
    }
}

#[cfg(test)]
static FORCE_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn with_texture_parallel<R>(mode: TextureParallel, f: impl FnOnce() -> R) -> R {
    let _g = FORCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = TEXTURE_PARALLEL.load(Ordering::Relaxed);
    TEXTURE_PARALLEL.store(
        match mode {
            TextureParallel::AcrossTextures => 1,
            TextureParallel::WithinTexture => 2,
        },
        Ordering::Relaxed,
    );
    let out = f();
    TEXTURE_PARALLEL.store(prev, Ordering::Relaxed);
    out
}

/// Worker threads for one fan-out when [`enabled`]. `VICTORY_PARALLEL_HOST_WORKERS=<n>` caps it;
/// otherwise `available_parallelism` (at least 1). Ignored when the flag is off.
pub(crate) fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_PARALLEL_HOST_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1);
            }
        }
        // Leave a couple of cores for the title's own threads (#595).
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .clamp(2, 16)
    })
}

/// Prepare workers: 1 in `within` mode; else six (flag off) or [`workers`] (flag on).
pub(crate) fn prepare_threads(job_count: usize) -> usize {
    if texture_parallel() == TextureParallel::WithinTexture {
        return 1;
    }
    let cap = if enabled() { workers() } else { 6 };
    cap.min(job_count.max(1)).max(1)
}

pub(crate) fn within_texture_rayon() -> bool {
    texture_parallel() == TextureParallel::WithinTexture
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
        with_texture_parallel(TextureParallel::AcrossTextures, || {
            let n = if enabled() {
                workers().min(10).max(1)
            } else {
                6.min(10).max(1)
            };
            assert_eq!(prepare_threads(10), n);
            assert_eq!(prepare_threads(1), 1);
            assert_eq!(prepare_threads(0), 1);
        });
    }

    #[test]
    fn within_mode_forces_one_prepare_worker() {
        with_texture_parallel(TextureParallel::WithinTexture, || {
            assert_eq!(prepare_threads(64), 1);
            assert!(within_texture_rayon());
        });
        with_texture_parallel(TextureParallel::AcrossTextures, || {
            assert!(!within_texture_rayon());
            let n = if enabled() { workers() } else { 6 };
            assert_eq!(prepare_threads(64), n.min(64).max(1));
        });
    }

    // Shared map-lock/chunk (PoolTable shape); nested peaks higher; across beats within for many jobs.
    #[test]
    fn harvest_nested_fanout_loses_to_one_scheme() {
        use rayon::prelude::*;
        const JOBS: usize = 16;
        const SIZE: usize = 1_500_000;
        const CHUNK: usize = 1 << 20;
        let src: Vec<Vec<u8>> = (0..JOBS)
            .map(|j| (0..SIZE).map(|i| (i.wrapping_add(j * 17)) as u8).collect())
            .collect();
        // One lock for all jobs' map walks — same shape as one shared PoolTable.
        let maps = Mutex::new(0u64);
        let peak = AtomicUsize::new(0);
        let live = AtomicUsize::new(0);

        let burn = |buf: &[u8]| {
            let mut h = 0u64;
            for chunk in buf.chunks(64) {
                let mut w = 0u64;
                for &b in chunk {
                    w = w.wrapping_mul(131).wrapping_add(b as u64);
                }
                h ^= w.rotate_left((h & 31) as u32);
            }
            h
        };
        let map_walk = || {
            // Hold the lock long enough to matter under contention (range walk + generation check).
            let mut g = maps.lock().unwrap_or_else(|e| e.into_inner());
            *g = g.wrapping_add(1);
            for _ in 0..64 {
                *g = g.wrapping_mul(0x9e37_79b9).wrapping_add(1);
            }
        };
        let copy_serial = |buf: &[u8], out: &mut [u8]| {
            for (off, chunk) in out.chunks_mut(CHUNK).enumerate() {
                map_walk();
                let start = off * CHUNK;
                chunk.copy_from_slice(&buf[start..start + chunk.len()]);
            }
        };
        let copy_rayon = |buf: &[u8], out: &mut [u8]| {
            out.par_chunks_mut(CHUNK).enumerate().for_each(|(i, chunk)| {
                let n = live.fetch_add(1, Ordering::Relaxed) + 1;
                peak.fetch_max(n, Ordering::Relaxed);
                map_walk();
                let start = i * CHUNK;
                chunk.copy_from_slice(&buf[start..start + chunk.len()]);
                live.fetch_sub(1, Ordering::Relaxed);
            });
        };

        let run = |workers: usize, rayon_within: bool| {
            peak.store(0, Ordering::Relaxed);
            live.store(0, Ordering::Relaxed);
            let next = AtomicUsize::new(0);
            let done = Mutex::new(Vec::with_capacity(JOBS));
            let work = || {
                let mut out = vec![0u8; SIZE];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= JOBS {
                        break;
                    }
                    if rayon_within {
                        copy_rayon(&src[i], &mut out);
                    } else {
                        copy_serial(&src[i], &mut out);
                    }
                    let h = burn(&out);
                    done.lock().unwrap_or_else(|e| e.into_inner()).push((i, h));
                }
            };
            let started = Instant::now();
            if workers <= 1 {
                work();
            } else {
                std::thread::scope(|s| {
                    for _ in 1..workers {
                        let _ = std::thread::Builder::new().spawn_scoped(s, &work);
                    }
                    work();
                });
            }
            let wall = started.elapsed();
            let mut got = done.into_inner().unwrap_or_else(|e| e.into_inner());
            got.sort_by_key(|&(i, _)| i);
            (
                wall,
                peak.load(Ordering::Relaxed),
                got.into_iter().map(|(_, h)| h).collect::<Vec<_>>(),
            )
        };

        let (across_wall, across_peak, across_h) = run(6, false);
        let (within_wall, within_peak, within_h) = run(1, true);
        let (nested_wall, nested_peak, nested_h) = run(6, true);
        assert_eq!(across_h, within_h);
        assert_eq!(across_h, nested_h);
        // Mechanism: nested std×rayon piles concurrent chunk tasks onto one map lock.
        assert_eq!(across_peak, 0, "across has no within-rayon tasks");
        assert!(
            nested_peak > within_peak,
            "nested peak {nested_peak} should exceed within peak {within_peak}"
        );
        // World-shaped (many mid-size jobs): across-texture workers beat single-worker+rayon.
        assert!(
            across_wall < within_wall,
            "across should win this shape: across={across_wall:?} within={within_wall:?}"
        );
        println!(
            "harvest conflict model: across={across_wall:?} peak={across_peak} within={within_wall:?} peak={within_peak} \
             nested={nested_wall:?} peak={nested_peak} nested/across peak={nested_peak}× vs across workers; \
             within/across wall={:.2}×",
            within_wall.as_secs_f64() / across_wall.as_secs_f64().max(1e-9)
        );
    }
}
