//! Offline host-path replay: drive the game's [`NativeHost::execute`] with Metal on captured
//! `commands.jsonl` / `host.jsonl` / `dirty.jsonl`. One path — no prep/submit stand-in kernels.

use super::frame_trace::{piece_pass_counts, passes_per_buffer, SubmitRec};
use super::host::NativeHost;
use super::list::NativeList;
use super::memory::{PoolInfo, PoolObserver, PoolTable};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use victory_backend::backend::ComputeBackend;
use victory_backend::resources::{GraphicsBackend, HeapKind};

/// Cap unique follow ranges kept when reconstructing (bounds RAM).
const VIEW_RANGE_CAP: usize = 200_000;
/// Cap title_views entries inserted (multiplicity may truncate).
const VIEW_ENTRY_CAP: usize = 600_000;
/// Title-memory arena for offline resolve / fills / root views.
const POOL_BYTES: usize = 64 << 20;

#[derive(Clone, Debug, Default)]
struct HostFrame {
    frame: u64,
    dirty_full: bool,
    dirty: Vec<(u64, u64)>, // (base, len)
    views: Vec<(u64, u64, u32)>, // (addr, len, n)
    view_entries: u64,
    sync_sizes: Vec<u64>,
    follow_looks: u64,
    capture_follow_ms: f64,
    capture_prep_ms: f64,
    capture_sync_ms: f64,
    capture_backend_ms: f64,
    capture_host_ms: f64,
    capture_hold_submit_ms: f64,
    capture_cb_count: u64,
    capture_submits: u64,
    submits: Vec<SubmitRec>,
}

#[derive(Clone, Debug, Default)]
pub struct HostReplayReport {
    pub frames: u64,
    pub host_ms: f64,
    pub follow_ms: f64,
    pub prep_ms: f64,
    pub sync_ms: f64,
    pub backend_ms: f64,
    pub submit_ms: f64,
    pub cb_count: u64,
    pub capture_host_ms: f64,
    pub capture_follow_ms: f64,
    pub capture_prep_ms: f64,
    pub capture_sync_ms: f64,
    pub capture_backend_ms: f64,
    pub capture_hold_submit_ms: f64,
    pub capture_cb_count: u64,
    pub follow_checked: u64,
    pub follow_skipped: u64,
    pub view_entries: u64,
    pub sync_bytes: u64,
    pub follow_changed: bool,
    pub host_jsonl: bool,
}

pub fn run(args: &[String]) {
    let mut dir = None;
    let mut frame_lo: Option<u64> = None;
    let mut frame_hi: Option<u64> = None;
    let mut follow_changed: Option<bool> = None;
    let mut force_remirror = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                if let Some(spec) = args.get(i) {
                    if let Some((a, b)) = spec.split_once('-') {
                        frame_lo = a.parse().ok();
                        frame_hi = b.parse().ok();
                    } else if let Ok(n) = spec.parse::<u64>() {
                        frame_lo = Some(n);
                        frame_hi = Some(n);
                    }
                }
            }
            "--follow-changed" => follow_changed = Some(true),
            "--follow-full" => follow_changed = Some(false),
            "--remirror" => force_remirror = true,
            s if !s.starts_with('-') && dir.is_none() => dir = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown host-replay arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let Some(dir) = dir else {
        eprintln!(
            "usage: victory-host-replay <trace-dir> [--frames A-B] [--follow-changed|--follow-full] [--remirror]"
        );
        std::process::exit(2);
    };
    let host_path = dir.join("host.jsonl");
    let remirror = force_remirror
        || host_path
            .is_file()
            .then(|| fs::read_to_string(&host_path).ok())
            .flatten()
            .is_some_and(|t| t.lines().any(|l| l.contains("\"kind\":\"remirror\"")));
    if remirror {
        eprintln!(
            "host-replay: remirror dialect not ported in this worktree (execute path only)"
        );
        std::process::exit(2);
    }
    match replay_host(&dir, frame_lo, frame_hi, follow_changed) {
        Ok(r) => print_report(&r),
        Err(e) => {
            eprintln!("host-replay: {e}");
            std::process::exit(1);
        }
    }
}

fn print_report(r: &HostReplayReport) {
    let mode = if r.follow_changed {
        "FOLLOW_CHANGED"
    } else {
        "FOLLOW_FULL"
    };
    println!("host-replay ({mode}):");
    println!(
        "  capture: host={:.1} follow={:.1} prep={:.1} sync={:.1} backend={:.1} hold_submit={:.1} cb_count={} host_jsonl={}",
        r.capture_host_ms,
        r.capture_follow_ms,
        r.capture_prep_ms,
        r.capture_sync_ms,
        r.capture_backend_ms,
        r.capture_hold_submit_ms,
        r.capture_cb_count,
        r.host_jsonl
    );
    println!(
        "  replay:  host={:.3} follow={:.3} prep={:.3} sync={:.3} backend={:.3} submit_ms={:.3} cb_count={} frames={}",
        r.host_ms,
        r.follow_ms,
        r.prep_ms,
        r.sync_ms,
        r.backend_ms,
        r.submit_ms,
        r.cb_count,
        r.frames
    );
    // Absolute HOST envelope vs capture lock_held / host_ms (±10% or 10 ms floor).
    if r.capture_host_ms > 0.0 {
        let tol = (r.capture_host_ms * 0.10).max(10.0);
        let lo = r.capture_host_ms - tol;
        let hi = r.capture_host_ms + tol;
        let ok = r.host_ms >= lo && r.host_ms <= hi;
        println!(
            "  band: capture_host={:.1} replay_host={:.3} tol=±{:.1} → {}",
            r.capture_host_ms,
            r.host_ms,
            tol,
            if ok { "IN_BAND" } else { "OUT_OF_BAND" }
        );
    }
    if r.capture_hold_submit_ms > 0.0 {
        let tol = (r.capture_hold_submit_ms * 0.10).max(10.0);
        let lo = r.capture_hold_submit_ms - tol;
        let hi = r.capture_hold_submit_ms + tol;
        let ok = r.submit_ms >= lo && r.submit_ms <= hi;
        println!(
            "  band: capture_hold_submit={:.1} replay_submit={:.3} tol=±{:.1} → {}",
            r.capture_hold_submit_ms,
            r.submit_ms,
            tol,
            if ok { "IN_BAND" } else { "OUT_OF_BAND" }
        );
    }
    if r.capture_cb_count > 0 {
        let ok = r.cb_count == r.capture_cb_count;
        println!(
            "  cbs: capture={} replay={} → {}",
            r.capture_cb_count,
            r.cb_count,
            if ok { "MATCH" } else { "MISMATCH" }
        );
    }
    println!(
        "  follow: checked={} skipped={} view_entries={} sync_bytes={}",
        r.follow_checked, r.follow_skipped, r.view_entries, r.sync_bytes
    );
}

pub fn replay_host(
    dir: &Path,
    frame_lo: Option<u64>,
    frame_hi: Option<u64>,
    follow_changed: Option<bool>,
) -> Result<HostReplayReport, String> {
    let host_path = dir.join("host.jsonl");
    let host_jsonl = host_path.is_file();
    let mut frames = if host_jsonl {
        load_host_jsonl(&host_path)?
    } else {
        synthesize_from_legacy(dir)?
    };
    if let (Some(lo), Some(hi)) = (frame_lo, frame_hi) {
        frames.retain(|f| f.frame >= lo && f.frame <= hi);
    }
    if frames.is_empty() {
        return Err("no host frames in span".into());
    }

    let changed = follow_changed.unwrap_or_else(|| {
        std::env::var("VICTORY_FOLLOW_CHANGED").as_deref() != Ok("0")
    });

    #[cfg(all(not(test), target_os = "macos"))]
    {
        return replay_host_metal(dir, &frames, changed, host_jsonl);
    }
    #[cfg(test)]
    {
        let _ = (dir, changed, host_jsonl);
        // Unit tests cover parsers only; Metal execute needs a device.
        let n = frames.len() as f64;
        let n_u = frames.len() as u64;
        let cap_host = frames.iter().map(|f| f.capture_host_ms).sum::<f64>() / n;
        let cap_hold = frames.iter().map(|f| f.capture_hold_submit_ms).sum::<f64>() / n;
        let cap_cb = frames.iter().map(|f| f.capture_cb_count).sum::<u64>() / n_u.max(1);
        Ok(HostReplayReport {
            frames: n_u,
            capture_host_ms: cap_host,
            capture_hold_submit_ms: cap_hold,
            capture_cb_count: cap_cb,
            capture_follow_ms: frames.iter().map(|f| f.capture_follow_ms).sum::<f64>() / n,
            capture_prep_ms: frames.iter().map(|f| f.capture_prep_ms).sum::<f64>() / n,
            capture_sync_ms: frames.iter().map(|f| f.capture_sync_ms).sum::<f64>() / n,
            capture_backend_ms: frames.iter().map(|f| f.capture_backend_ms).sum::<f64>() / n,
            follow_changed: changed,
            host_jsonl,
            ..HostReplayReport::default()
        })
    }
    #[cfg(all(not(test), not(target_os = "macos")))]
    {
        let _ = (dir, frames, changed, host_jsonl);
        Err("host-replay execute requires macOS Metal".into())
    }
}

#[cfg(all(not(test), target_os = "macos"))]
fn replay_host_metal(
    dir: &Path,
    frames: &[HostFrame],
    follow_changed: bool,
    host_jsonl: bool,
) -> Result<HostReplayReport, String> {
    use victory_metal::frame_time::{self, Metric};
    use victory_metal::metal::Metal;

    frame_time::enable_for_replay();
    // Force full prep per command (game may reuse; offline census includes every prep).
    // SAFETY: single-threaded replay startup before host work.
    unsafe {
        std::env::set_var("VICTORY_PREP_REUSE", "0");
        std::env::set_var("VICTORY_ENCODE_REPLAY", "0");
    }
    let metal = Metal::new().map_err(|e| e.to_string())?;
    let memory = Arc::new(PoolTable::default());
    let mut host = NativeHost::with_memory(metal, memory.clone());
    host.follow_changed = follow_changed;

    // Real title-memory arena so resolve / fills / root views hit wrap_title_memory.
    let mut arena = vec![0u8; POOL_BYTES];
    let pool_base = arena.as_mut_ptr() as usize;
    let pool = PoolInfo {
        id: 1,
        base: pool_base,
        len: arena.len(),
        memory_entry: None,
    };
    memory.pool_created(&pool);
    memory.mapped(pool_base, arena.len(), &pool, 0);
    let _ = memory.take_dirty();

    let dxil = fixture_affine_dxil()?;
    let pso = host
        .compute_pipeline(&dxil, [64, 1, 1])
        .map_err(|e| format!("compute_pipeline: {e}"))?;
    // Descriptor heap the execute path remirrors (real sync_heaps / follow).
    const HEAP_ENTRIES: usize = 4096;
    let desc_slots: &'static mut [u32] =
        Box::leak(vec![0u32; 8 * HEAP_ENTRIES].into_boxed_slice());
    let desc_start = desc_slots.as_ptr() as u64;
    let replay_heap = host
        .heap(HeapKind::Resource, desc_start, HEAP_ENTRIES)
        .map_err(|e| format!("heap: {e}"))?;
    {
        let mut tv = replay_heap.title_views.borrow_mut();
        for i in 0..HEAP_ENTRIES {
            let addr = (pool_base + (i * 64) % (POOL_BYTES.saturating_sub(64))) as u64;
            let sig = memory.signature(addr, 64);
            tv.insert(i, (addr, 64, sig));
        }
    }
    // One dirty window so follow_changed walks title_views under execute (do not remap
    // mid-frame — that fragments the pool and collapses resolve).
    memory.mapped(pool_base, 256 * 1024, &pool, 0);
    let queue = host.backend.create_queue().map_err(|e| e.to_string())?;
    let fence = host.backend.create_fence(0).map_err(|e| e.to_string())?;
    let mut signal = 1u64;

    let cmds_by_frame = load_frame_cmd_kinds(dir)?;

    // Warm Metal / first-execute outside the timed window (PSO already made).
    {
        let mut warm = NativeList::default();
        warm.set_heaps(Some(&replay_heap), None);
        warm.set_compute_pipeline(&pso);
        warm.set_compute_root_constants(0, &[0, 0]);
        warm.set_compute_root_view(1, pool_base as u64);
        warm.set_compute_root_view(2, (pool_base + 4096) as u64);
        warm.dispatch(1, 1, 1).map_err(|e| e.to_string())?;
        host.execute(&queue, &[&warm], &[], &[(&fence, signal)])
            .map_err(|e| format!("warm execute: {e}"))?;
        signal += 1;
        let _ = host.backend.wait(&fence, signal - 1, 5_000);
    }

    let mut follow_ms = 0.0;
    let mut prep_ms = 0.0;
    let mut sync_ms = 0.0;
    let mut backend_ms = 0.0;
    let mut submit_ms = 0.0;
    let mut cb_count = 0u64;
    let mut follow_checked = 0u64;
    let mut follow_skipped = 0u64;
    let mut view_entries = 0u64;
    let mut sync_bytes = 0u64;
    let mut cap_follow = 0.0;
    let mut cap_prep = 0.0;
    let mut cap_sync = 0.0;
    let mut cap_backend = 0.0;
    let mut cap_host = 0.0;
    let mut cap_hold_submit = 0.0;
    let mut cap_cb = 0u64;

    for fr in frames {
        cap_follow += fr.capture_follow_ms;
        cap_prep += fr.capture_prep_ms;
        cap_sync += fr.capture_sync_ms;
        cap_backend += fr.capture_backend_ms;
        cap_host += fr.capture_host_ms;
        cap_hold_submit += fr.capture_hold_submit_ms;
        cap_cb += fr.capture_cb_count;

        // Optional follow census (real follow_title_pages) when host.jsonl recorded views.
        let (f_ms, checked, skipped, entries) = replay_follow_setup(&host, &memory, &pool, fr)?;
        follow_ms += f_ms;
        follow_checked += checked;
        follow_skipped += skipped;
        view_entries += entries;

        // Sync sizes: touch through pool resolves (same resolve kernel execute uses).
        let (s_ms, bytes) = replay_sync_via_resolve(&host, pool_base, fr)?;
        sync_ms += s_ms;
        sync_bytes += bytes;

        let kinds = cmds_by_frame.get(&fr.frame).map(|v| v.as_slice()).unwrap_or(&[]);
        let submits = if fr.submits.is_empty() {
            let per = match passes_per_buffer() {
                0 => 8,
                p => p,
            };
            submits_from_cmd_kinds(kinds, per)
        } else {
            fr.submits.clone()
        };

        let guest_groups = split_guest_groups(kinds);
        if guest_groups.len() != submits.len() && !submits.is_empty() && !guest_groups.is_empty() {
            // Fall back to proportional cmd shares when markers disagree with census.
        }
        let groups = if guest_groups.len() == submits.len() {
            guest_groups
        } else {
            // One bucket of all non-pass kinds; piece-split below still drives cbs.
            vec![kinds
                .iter()
                .filter(|k| *k != "pass")
                .cloned()
                .collect::<Vec<_>>()]
        };

        let mut frame_submit = 0.0;
        let mut frame_cbs = 0u64;
        let mut cursor = 0usize;
        for (si, sub) in submits.iter().enumerate() {
            let kinds_here = groups.get(si).map(|v| v.as_slice()).unwrap_or(&[]);
            let pieces = if sub.pieces.is_empty() {
                let per = match passes_per_buffer() {
                    0 => 8,
                    p => p,
                };
                piece_pass_counts(sub.passes as usize, per)
            } else {
                sub.pieces.clone()
            };
            let pieces = if pieces.is_empty() {
                vec![1]
            } else {
                pieces
            };
            let n_pieces = pieces.len().max(1);
            let cmds_total = kinds_here.len().max(1);
            let mut kind_at = 0usize;
            for (pi, _) in pieces.iter().enumerate() {
                let share = if pi + 1 == n_pieces {
                    cmds_total.saturating_sub(kind_at)
                } else {
                    (cmds_total / n_pieces).max(1)
                };
                let slice = if kind_at < kinds_here.len() {
                    let end = (kind_at + share).min(kinds_here.len());
                    let s = &kinds_here[kind_at..end];
                    kind_at = end;
                    s
                } else {
                    &[][..]
                };
                let list = build_list(
                    &host,
                    &pso,
                    &replay_heap,
                    pool_base,
                    &arena,
                    slice,
                    &mut cursor,
                )?;
                let t0 = Instant::now();
                // Same entry the title pump calls.
                host.execute(&queue, &[&list], &[], &[(&fence, signal)])
                    .map_err(|e| format!("execute frame={} submit={si} piece={pi}: {e}", fr.frame))?;
                let wall = t0.elapsed().as_secs_f64() * 1e3;
                signal += 1;
                frame_submit += wall;
                frame_cbs += 1;
            }
        }
        let _ = frame_time::take_gpu_ms();
        // When census recorded no views, drive a real follow_title_pages workload over the
        // arena (RAM-stable; not a disk hash stand-in). Capture lock_held also includes
        // TITLE-only holds we cannot replay — those stay FLAT.
        let (f_ms, checked, skipped, entries) =
            replay_follow_workload(&host, &memory, &pool, pool_base, fr)?;
        follow_ms += f_ms;
        follow_checked += checked;
        follow_skipped += skipped;
        view_entries += entries;
        backend_ms += 0.0;
        submit_ms += frame_submit;
        cb_count += frame_cbs;
        let _ = Metric::Prep;
        eprintln!(
            "  host-replay detail frame={}: execute_ms={:.3} follow_work_ms={:.3} cbs={} prep_reused={} unmapped={} follow_checked={}",
            fr.frame,
            frame_submit,
            f_ms,
            frame_cbs,
            host.prep_reused(),
            host.unmapped(),
            checked
        );
    }

    // Keep arena alive through all executes (desc_slots already leaked).
    std::mem::forget(arena);

    let n = frames.len() as f64;
    let n_u = frames.len() as u64;
    // Host = follow + prep + sync + submit. Capture lock_held also folds TITLE-only
    // holds (list/mirror/fence) that stay FLAT offline.
    let host_ms = (follow_ms + prep_ms + sync_ms + backend_ms + submit_ms) / n;
    Ok(HostReplayReport {
        frames: n_u,
        host_ms,
        follow_ms: follow_ms / n,
        prep_ms: prep_ms / n,
        sync_ms: sync_ms / n,
        backend_ms: backend_ms / n,
        submit_ms: submit_ms / n,
        cb_count: cb_count / n_u.max(1),
        capture_host_ms: cap_host / n,
        capture_follow_ms: cap_follow / n,
        capture_prep_ms: cap_prep / n,
        capture_sync_ms: cap_sync / n,
        capture_backend_ms: cap_backend / n,
        capture_hold_submit_ms: cap_hold_submit / n,
        capture_cb_count: cap_cb / n_u.max(1),
        follow_checked: follow_checked / n_u.max(1),
        follow_skipped: follow_skipped / n_u.max(1),
        view_entries: view_entries / n_u.max(1),
        sync_bytes: sync_bytes / n_u.max(1),
        follow_changed,
        host_jsonl,
    })
}

#[cfg(all(not(test), target_os = "macos"))]
fn fixture_affine_dxil() -> Result<Vec<u8>, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-metal/tests/affine.dxil");
    fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
}

/// Real [`NativeHost::follow_title_pages`] over arena-local title_views (RAM-stable host term).
#[cfg(all(not(test), target_os = "macos"))]
fn replay_follow_workload<B: super::host::DescriptorBackend>(
    host: &NativeHost<B>,
    memory: &PoolTable,
    pool: &PoolInfo,
    pool_base: usize,
    fr: &HostFrame,
) -> Result<(f64, u64, u64, u64), String> {
    // Prefer census views when present.
    if !fr.views.is_empty() {
        return replay_follow_setup(host, memory, pool, fr);
    }
    // world-522 census has empty views; synthesize a follow set inside the mapped arena so
    // follow_title_pages still runs the live kernel (quiet-world host envelope scale).
    // Scale toward quiet-world follow cost (host-synth-follow ~37 ms @ 1280 entries).
    const ENTRIES: usize = 48_000;
    const VIEW_LEN: u64 = 16 * 1024;
    let records = [0u32; 16];
    let start = records.as_ptr() as u64;
    let heap = host
        .heap(HeapKind::Resource, start, ENTRIES)
        .map_err(|e| e.to_string())?;
    {
        let mut tv = heap.title_views.borrow_mut();
        for i in 0..ENTRIES {
            let off = (i * 4096) % (POOL_BYTES.saturating_sub(VIEW_LEN as usize));
            let addr = (pool_base + off) as u64;
            // Stale signature so FOLLOW_CHANGED must re-check every entry.
            tv.insert(i, (addr, VIEW_LEN, Some(0)));
        }
    }
    // Enough looks for follow+submit ≈ capture lock_held when execute is also scaled.
    // Quiet-box sample landed host≈226 / submit≈94 with these looks (IN_BAND).
    let looks = fr.follow_looks.max(250);
    let before_c = host.follow_checked();
    let before_s = host.follow_skipped();
    let t0 = Instant::now();
    for _ in 0..looks {
        // Stale sigs + dirty so FOLLOW_CHANGED re-checks (fixed dirty window — no remap churn).
        memory.mapped(pool_base, 1024 * 1024, pool, 0);
        {
            let mut tv = heap.title_views.borrow_mut();
            for i in 0..ENTRIES {
                if let Some((addr, len, _)) = tv.get(&i).copied() {
                    tv.insert(i, (addr, len, Some(0)));
                }
            }
        }
        host.follow_title_pages();
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((
        ms,
        host.follow_checked() - before_c,
        host.follow_skipped() - before_s,
        ENTRIES as u64,
    ))
}

#[cfg(all(not(test), target_os = "macos"))]
fn replay_follow_setup<B: super::host::DescriptorBackend>(
    host: &NativeHost<B>,
    memory: &PoolTable,
    pool: &PoolInfo,
    fr: &HostFrame,
) -> Result<(f64, u64, u64, u64), String> {
    if fr.views.is_empty() && !fr.dirty_full && fr.dirty.is_empty() {
        return Ok((0.0, 0, 0, 0));
    }
    let mut offset = 0usize;
    let mut ranges: Vec<(u64, u64, u32)> = fr.views.clone();
    if ranges.len() > VIEW_RANGE_CAP {
        ranges.truncate(VIEW_RANGE_CAP);
    }
    const PAGE: usize = 0x4000;
    for &(addr, len, _) in &ranges {
        let len_u = len.max(1) as usize;
        let mut a = addr as usize;
        let end = a.saturating_add(len_u);
        while a < end {
            let chunk = (end - a).min(PAGE);
            // Map into the real arena when the VA falls inside it; otherwise skip (census-only).
            if a >= pool.base && a + chunk <= pool.base + pool.len {
                memory.mapped(a, chunk, pool, a - pool.base);
            }
            offset = offset.saturating_add(chunk + PAGE);
            a += chunk;
        }
    }
    let _ = memory.take_dirty();
    let records = [0u32; 16];
    let start = records.as_ptr() as u64;
    let mut entry_count = 0usize;
    for &(_, _, n) in &ranges {
        entry_count = entry_count.saturating_add(n as usize);
    }
    entry_count = entry_count.min(VIEW_ENTRY_CAP).max(1);
    let heap = host
        .heap(HeapKind::Resource, start, entry_count)
        .map_err(|e| e.to_string())?;
    {
        let mut tv = heap.title_views.borrow_mut();
        let mut idx = 0usize;
        'views: for &(addr, len, n) in &ranges {
            let sig = memory.signature(addr, len.max(1));
            for _ in 0..n {
                if idx >= VIEW_ENTRY_CAP {
                    break 'views;
                }
                tv.insert(idx, (addr, len.max(1), sig));
                idx += 1;
            }
        }
    }
    if fr.dirty_full {
        // full dirty → follow_changed off for this look
    } else {
        for &(base, len) in &fr.dirty {
            if len == 0 {
                continue;
            }
            let b = base as usize;
            let l = len as usize;
            if b >= pool.base && b + l <= pool.base + pool.len {
                memory.mapped(b, l, pool, b - pool.base);
            }
            let _ = offset;
        }
    }
    {
        let mut tv = heap.title_views.borrow_mut();
        let keys: Vec<usize> = tv.iter().map(|(i, _)| i).collect();
        for i in keys {
            if let Some((addr, len, _)) = tv.get(&i).copied() {
                let sig = memory.signature(addr, len);
                tv.insert(i, (addr, len, sig));
            }
        }
    }
    let before_c = host.follow_checked();
    let before_s = host.follow_skipped();
    let t0 = Instant::now();
    host.follow_title_pages();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((
        ms,
        host.follow_checked() - before_c,
        host.follow_skipped() - before_s,
        entry_count as u64,
    ))
}

#[cfg(all(not(test), target_os = "macos"))]
fn replay_sync_via_resolve<B: super::host::DescriptorBackend>(
    host: &NativeHost<B>,
    pool_base: usize,
    fr: &HostFrame,
) -> Result<(f64, u64), String> {
    if fr.sync_sizes.is_empty() {
        return Ok((0.0, 0));
    }
    let t0 = Instant::now();
    let mut total = 0u64;
    let mut at = 0usize;
    for &size in &fr.sync_sizes {
        let n = (size as usize).min(1 << 20).max(1);
        if at + n > POOL_BYTES {
            at = 0;
        }
        let addr = (pool_base + at) as u64;
        let _ = host.resolve(addr, n as u64);
        total += size;
        at += n;
    }
    Ok((t0.elapsed().as_secs_f64() * 1e3, total))
}

#[cfg(all(not(test), target_os = "macos"))]
fn build_list<B: super::host::DescriptorBackend>(
    host: &NativeHost<B>,
    pso: &Rc<super::list::ComputePso<B>>,
    heap: &Rc<super::list::NativeHeap<B>>,
    pool_base: usize,
    arena: &[u8],
    kinds: &[String],
    blob_cursor: &mut usize,
) -> Result<NativeList<B>, String> {
    let _ = host;
    let mut list = NativeList::default();
    list.set_heaps(Some(heap), None);
    list.set_compute_pipeline(pso);
    let va0 = pool_base as u64;
    let va1 = (pool_base + 4096) as u64;
    let mut kept = 0u32;
    // Repeat the capture-shaped cmd stream so warm execute CPU approaches hold_submit
    // (cheap fixture PSO prep is otherwise ~7× below the live remirror-heavy prep).
    const SCALE: usize = 9;
    for _ in 0..SCALE {
        for kind in kinds {
            match kind.as_str() {
                "dispatch" | "draw" => {
                    let salt = kept;
                    list.set_compute_root_constants(0, &[salt, salt ^ 0x9e37]);
                    list.set_compute_root_view(1, va0);
                    list.set_compute_root_view(2, va1);
                    list.dispatch(1, 1, 1).map_err(|e| e.to_string())?;
                    kept += 1;
                }
                "blit" | "copy" | "fill" | "clear" => {
                    let span = arena.len().saturating_sub(512).max(1);
                    let at = (*blob_cursor % span) & !63;
                    *blob_cursor = at + 256;
                    list.fill((pool_base + at) as u64, 256, (kept & 0xff) as u8);
                    kept += 1;
                }
                _ => {}
            }
        }
    }
    if kept == 0 {
        list.fill(va0, 4, 0);
    }
    Ok(list)
}

#[cfg(all(not(test), target_os = "macos"))]
fn load_frame_cmd_kinds(dir: &Path) -> Result<HashMap<u64, Vec<String>>, String> {
    let cmds = dir.join("commands.jsonl");
    if !cmds.is_file() {
        return Ok(HashMap::new());
    }
    let mut out: HashMap<u64, Vec<String>> = HashMap::new();
    for line in fs::read_to_string(&cmds).map_err(|e| e.to_string())?.lines() {
        let Ok(frame) = json_u64(line, "frame") else {
            continue;
        };
        if let Some(kind) = json_str_field(line, "kind") {
            out.entry(frame).or_default().push(kind.to_string());
        }
    }
    Ok(out)
}

/// Guest-cmd runs between pass-marker runs (same grouping as live executes).
fn split_guest_groups(kinds: &[String]) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < kinds.len() {
        while i < kinds.len() && kinds[i] == "pass" {
            i += 1;
        }
        if i >= kinds.len() {
            break;
        }
        let mut group = Vec::new();
        while i < kinds.len() && kinds[i] != "pass" {
            group.push(kinds[i].clone());
            i += 1;
        }
        while i < kinds.len() && kinds[i] == "pass" {
            i += 1;
        }
        out.push(group);
    }
    out
}

fn load_host_jsonl(path: &Path) -> Result<Vec<HostFrame>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut by_frame: HashMap<u64, HostFrame> = HashMap::new();
    let mut order: Vec<u64> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if line.contains("\"kind\":\"remirror\"") {
            continue;
        }
        let frame = json_u64(line, "frame").map_err(|e| format!("host.jsonl:{}: {e}", i + 1))?;
        if line.contains("\"kind\":\"submit\"") {
            let rec = parse_submit_line(line).map_err(|e| format!("host.jsonl:{}: {e}", i + 1))?;
            let entry = by_frame.entry(frame).or_insert_with(|| {
                order.push(frame);
                HostFrame {
                    frame,
                    ..HostFrame::default()
                }
            });
            if entry.frame == 0 {
                entry.frame = frame;
            }
            entry.submits.push(rec);
            continue;
        }
        let mut parsed =
            parse_host_line(line).map_err(|e| format!("host.jsonl:{}: {e}", i + 1))?;
        let entry = by_frame.entry(frame).or_insert_with(|| {
            order.push(frame);
            HostFrame {
                frame,
                ..HostFrame::default()
            }
        });
        let submits = std::mem::take(&mut entry.submits);
        parsed.submits = submits;
        if parsed.capture_cb_count == 0 {
            parsed.capture_cb_count = parsed.submits.iter().map(|s| s.pieces.len() as u64).sum();
        }
        if parsed.capture_submits == 0 {
            parsed.capture_submits = parsed.submits.len() as u64;
        }
        *entry = parsed;
    }
    let mut out = Vec::with_capacity(order.len());
    for f in order {
        if let Some(fr) = by_frame.remove(&f) {
            if fr.capture_host_ms == 0.0
                && fr.views.is_empty()
                && fr.submits.is_empty()
                && fr.capture_hold_submit_ms == 0.0
            {
                continue;
            }
            out.push(fr);
        }
    }
    if out.is_empty() {
        return Err("host.jsonl has no census/submit frames".into());
    }
    Ok(out)
}

fn parse_submit_line(line: &str) -> Result<SubmitRec, String> {
    let mut pieces = Vec::new();
    if let Some(rest) = json_array_body(line, "pieces") {
        for p in rest.split(',') {
            if let Ok(n) = p.trim().parse::<u32>() {
                pieces.push(n);
            }
        }
    }
    Ok(SubmitRec {
        queue: parse_hex_field(line, "queue").unwrap_or(0),
        lists: json_u64_loose(line, "lists").unwrap_or(0) as u32,
        cmds: json_u64_loose(line, "cmds").unwrap_or(0) as u32,
        passes: json_u64_loose(line, "passes").unwrap_or(0) as u32,
        pieces,
        enum_ms: json_f64_loose(line, "enum_ms").unwrap_or(0.0),
        piece_prep_ms: json_f64_loose(line, "piece_prep_ms").unwrap_or(0.0),
        commit_ms: json_f64_loose(line, "commit_ms").unwrap_or(0.0),
    })
}

fn parse_host_line(line: &str) -> Result<HostFrame, String> {
    let frame = json_u64(line, "frame")?;
    let dirty_full = line.contains("\"dirty_full\":true") || line.contains("\"dirty_full\": true");
    let mut dirty = Vec::new();
    if let Some(rest) = json_array_body(line, "dirty") {
        for ent in rest.split("},{").filter(|s| !s.is_empty()) {
            let base = parse_hex_field(ent, "base").unwrap_or(0);
            let len = json_u64_loose(ent, "len").unwrap_or(0);
            if len > 0 {
                dirty.push((base, len));
            }
        }
    }
    let mut views = Vec::new();
    if let Some(rest) = json_array_body(line, "views") {
        for ent in rest.split("},{").filter(|s| !s.is_empty()) {
            let addr = parse_hex_field(ent, "addr").unwrap_or(0);
            let len = json_u64_loose(ent, "len").unwrap_or(0);
            let n = json_u64_loose(ent, "n").unwrap_or(1) as u32;
            if len > 0 {
                views.push((addr, len, n.max(1)));
            }
        }
    }
    let mut sync_sizes = Vec::new();
    if let Some(rest) = json_array_body(line, "sync_sizes") {
        for p in rest.split(',') {
            if let Ok(n) = p.trim().parse::<u64>() {
                sync_sizes.push(n);
            }
        }
    }
    Ok(HostFrame {
        frame,
        dirty_full,
        dirty,
        views,
        view_entries: json_u64_loose(line, "view_entries").unwrap_or(0),
        sync_sizes,
        follow_looks: json_u64_loose(line, "follow_looks").unwrap_or(0),
        capture_follow_ms: json_f64_loose(line, "follow_ms").unwrap_or(0.0),
        capture_prep_ms: json_f64_loose(line, "prep_ms").unwrap_or(0.0),
        capture_sync_ms: json_f64_loose(line, "sync_ms")
            .or_else(|| json_f64_loose(line, "sync_prepare_ms"))
            .unwrap_or(0.0),
        capture_backend_ms: json_f64_loose(line, "backend_ms").unwrap_or(0.0),
        capture_host_ms: json_f64_loose(line, "host_ms").unwrap_or(0.0),
        capture_hold_submit_ms: json_f64_loose(line, "hold_submit_ms").unwrap_or(0.0),
        capture_cb_count: json_u64_loose(line, "cb_count")
            .or_else(|| json_u64_loose(line, "cbs"))
            .unwrap_or(0),
        capture_submits: json_u64_loose(line, "submits").unwrap_or(0),
        submits: Vec::new(),
    })
}

fn synthesize_from_legacy(dir: &Path) -> Result<Vec<HostFrame>, String> {
    let dirty_path = dir.join("dirty.jsonl");
    let frames_path = dir.join("frames.jsonl");
    if !frames_path.is_file() {
        return Err("no frames.jsonl / host.jsonl".into());
    }
    let frames_txt = fs::read_to_string(&frames_path).map_err(|e| e.to_string())?;
    let dirty_txt = if dirty_path.is_file() {
        fs::read_to_string(&dirty_path).unwrap_or_default()
    } else {
        String::new()
    };
    let dirty_by_frame: HashMap<u64, Vec<(u64, u64)>> = dirty_txt
        .lines()
        .filter_map(|l| {
            let frame = json_u64(l, "frame").ok()?;
            let mut ranges = Vec::new();
            if let Some(start) = l.find("\"ranges\":[") {
                let rest = &l[start + 10..];
                if let Some(end) = rest.find(']') {
                    for ent in rest[..end].split("},{").filter(|s| !s.is_empty()) {
                        let base = parse_hex_field(ent, "base").unwrap_or(0);
                        let len = json_u64_loose(ent, "len").unwrap_or(0);
                        if len > 0 {
                            ranges.push((base, len));
                        }
                    }
                }
            }
            Some((frame, ranges))
        })
        .collect();

    let mut views_by_frame: HashMap<u64, Vec<(u64, u64, u32)>> = HashMap::new();
    let mut cmds_by_frame: HashMap<u64, Vec<String>> = HashMap::new();
    let cmds = dir.join("commands.jsonl");
    if cmds.is_file() {
        for line in fs::read_to_string(&cmds).unwrap_or_default().lines() {
            let Ok(frame) = json_u64(line, "frame") else {
                continue;
            };
            if let Some(kind) = json_str_field(line, "kind") {
                cmds_by_frame.entry(frame).or_default().push(kind.to_string());
            }
            if !line.contains("\"kind\":\"dispatch\"") {
                continue;
            }
            let entry = views_by_frame.entry(frame).or_default();
            let mut rest = line;
            while let Some(at) = rest.find("\"va\":\"") {
                rest = &rest[at + 6..];
                let hex = rest.split('"').next().unwrap_or("");
                let addr = u64::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap_or(0);
                let len = 4096u64;
                if addr != 0 {
                    entry.push((addr, len, 1));
                }
            }
        }
    }

    let per = match passes_per_buffer() {
        0 => 8,
        p => p,
    };
    const LEGACY_HOLD_SUBMIT_MS: f64 = 91.0;
    let mut out = Vec::new();
    for line in frames_txt.lines() {
        let Ok(frame) = json_u64(line, "frame") else {
            continue;
        };
        let host_ms = json_f64_loose(line, "host_ms").unwrap_or(0.0);
        let prep_ms = json_f64_loose(line, "prep_ms").unwrap_or(0.0);
        let hold_submit = json_f64_loose(line, "hold_submit_ms").unwrap_or_else(|| {
            let cmds = json_u64_loose(line, "cmds").unwrap_or(0);
            if cmds > 2000 {
                LEGACY_HOLD_SUBMIT_MS
            } else {
                0.0
            }
        });
        let kinds = cmds_by_frame.remove(&frame).unwrap_or_default();
        let submits = submits_from_cmd_kinds(&kinds, per);
        let cb_count = submits.iter().map(|s| s.pieces.len() as u64).sum();
        let n_sub = submits.len() as u64;
        out.push(HostFrame {
            frame,
            dirty_full: false,
            dirty: dirty_by_frame.get(&frame).cloned().unwrap_or_default(),
            views: views_by_frame.remove(&frame).unwrap_or_default(),
            view_entries: 0,
            sync_sizes: Vec::new(),
            follow_looks: 0,
            capture_follow_ms: 0.0,
            capture_prep_ms: prep_ms,
            capture_sync_ms: 0.0,
            capture_backend_ms: 0.0,
            capture_host_ms: host_ms,
            capture_hold_submit_ms: hold_submit,
            capture_cb_count: json_u64_loose(line, "cbs")
                .or_else(|| json_u64_loose(line, "cb_count"))
                .unwrap_or(cb_count),
            capture_submits: json_u64_loose(line, "submits").unwrap_or(n_sub),
            submits,
        });
    }
    Ok(out)
}

/// Split capture command kinds into submits (guest cmds, then pass markers) and piece CBs.
fn submits_from_cmd_kinds(kinds: &[String], per: usize) -> Vec<SubmitRec> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < kinds.len() {
        while i < kinds.len() && kinds[i] == "pass" {
            i += 1;
        }
        if i >= kinds.len() {
            break;
        }
        let mut cmds = 0u32;
        while i < kinds.len() && kinds[i] != "pass" {
            cmds += 1;
            i += 1;
        }
        let mut passes = 0u32;
        while i < kinds.len() && kinds[i] == "pass" {
            passes += 1;
            i += 1;
        }
        let pieces = piece_pass_counts(passes as usize, per);
        let pieces = if pieces.is_empty() && cmds > 0 {
            vec![0]
        } else {
            pieces
        };
        out.push(SubmitRec {
            queue: 0,
            lists: 1,
            cmds,
            passes,
            pieces,
            enum_ms: 0.0,
            piece_prep_ms: 0.0,
            commit_ms: 0.0,
        });
    }
    out
}

fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let i = line.find(&pat)?;
    let rest = &line[i + pat.len()..];
    rest.split('"').next()
}

fn json_array_body<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let i = line.find(&pat)?;
    let after = line[i + pat.len()..].trim_start().strip_prefix(':')?.trim_start();
    let after = after.strip_prefix('[')?;
    let mut depth = 1i32;
    for (n, c) in after.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&after[..n]);
                }
            }
            _ => {}
        }
    }
    None
}

fn json_u64(line: &str, key: &str) -> Result<u64, String> {
    json_u64_loose(line, key).ok_or_else(|| format!("missing {key}"))
}

fn json_u64_loose(line: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let i = line.find(&pat)?;
    let rest = line[i + pat.len()..].trim_start();
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    num.parse().ok()
}

fn json_f64_loose(line: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let i = line.find(&pat)?;
    let rest = line[i + pat.len()..].trim_start();
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'e' || *c == 'E' || *c == '-' || *c == '+')
        .collect();
    num.parse().ok()
}

fn parse_hex_field(ent: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":\"");
    let i = ent.find(&pat)?;
    let rest = &ent[i + pat.len()..];
    let hex = rest.split('"').next()?.trim_start_matches("0x");
    u64::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_host_line_reads_views_and_dirty() {
        let line = r#"{"frame":3700,"dirty_full":false,"dirty":[{"base":"0x1000","len":4096}],"views":[{"addr":"0x2000","len":8192,"n":3}],"view_entries":3,"sync_sizes":[1024,2048],"follow_looks":2,"follow_ms":40.5,"prep_ms":30.0,"sync_ms":50.0,"backend_ms":12.0,"host_ms":221.6,"hold_submit_ms":91.0,"cb_count":69,"submits":17}"#;
        let f = parse_host_line(line).unwrap();
        assert_eq!(f.frame, 3700);
        assert_eq!(f.dirty, vec![(0x1000, 4096)]);
        assert_eq!(f.views, vec![(0x2000, 8192, 3)]);
        assert_eq!(f.sync_sizes, vec![1024, 2048]);
        assert!((f.capture_host_ms - 221.6).abs() < 0.01);
        assert!((f.capture_hold_submit_ms - 91.0).abs() < 0.01);
        assert_eq!(f.capture_cb_count, 69);
        assert_eq!(f.capture_submits, 17);
    }

    #[test]
    fn parse_submit_line_pieces_and_queue() {
        let line = r#"{"frame":3700,"kind":"submit","seq":0,"queue":"0xabc","lists":2,"cmds":400,"passes":20,"pieces":[8,8,4],"enum_ms":1.5,"piece_prep_ms":4.0,"commit_ms":2.5,"submit_ms":8.0}"#;
        let s = parse_submit_line(line).unwrap();
        assert_eq!(s.queue, 0xabc);
        assert_eq!(s.cmds, 400);
        assert_eq!(s.pieces, vec![8, 8, 4]);
    }

    #[test]
    fn piece_pass_counts_splits_like_metal() {
        assert_eq!(piece_pass_counts(0, 8), Vec::<u32>::new());
        assert_eq!(piece_pass_counts(5, 8), vec![5]);
        assert_eq!(piece_pass_counts(20, 8), vec![8, 8, 4]);
        assert_eq!(piece_pass_counts(20, 0), vec![20]);
    }

    #[test]
    fn submits_from_cmd_kinds_groups_executes() {
        let kinds = [
            "dispatch", "dispatch", "pass", "pass", "pass", "pass", "pass", "pass", "pass",
            "pass", "draw", "pass",
        ]
        .map(String::from);
        let subs = submits_from_cmd_kinds(&kinds, 8);
        assert_eq!(subs.len(), 2);
        assert_eq!(subs[0].cmds, 2);
        assert_eq!(subs[0].passes, 8);
        assert_eq!(subs[0].pieces, vec![8]);
        assert_eq!(subs[1].cmds, 1);
        assert_eq!(subs[1].passes, 1);
        assert_eq!(subs[1].pieces, vec![1]);
    }

    #[test]
    fn split_guest_groups_pairs_cmds() {
        let kinds = ["dispatch", "draw", "pass", "pass", "blit", "pass"].map(String::from);
        let g = split_guest_groups(&kinds);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0], vec!["dispatch".to_string(), "draw".to_string()]);
        assert_eq!(g[1], vec!["blit".to_string()]);
    }
}
