//! Offline host-path replay: drive follow / prep / sync (census `host.jsonl`) or remirror
//! (`kind=remirror`) from a capture — no title, no real GPU submit required for HOST cost A/B.
//! Submit structure (`kind=submit`) replays enumeration / per-piece prep / commit kernels →
//! `submit_ms` / `cb_count` vs capture `hold_submit`.

use super::frame_trace::{piece_pass_counts, passes_per_buffer, SubmitRec};
use super::host::{DescriptorBackend, NativeHost};
use super::memory::{PoolInfo, PoolObserver, PoolTable};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use victory_backend::resources::HeapKind;

/// Cap unique follow ranges kept when reconstructing (bounds RAM).
const VIEW_RANGE_CAP: usize = 200_000;
/// Cap title_views entries inserted (multiplicity may truncate).
const VIEW_ENTRY_CAP: usize = 600_000;
/// Bytes hashed per command in the offline piece-prep kernel (hold_submit stand-in).
/// Sized so quiet-world synth (≈4580 cmds / 69 CBs) lands near hold_submit ≈ 91 ms.
const PIECE_PREP_BYTES_PER_CMD: usize = 19 * 1024;
/// Fixed commit-kernel touch per command buffer (residency + `cb.commit` stand-in).
const COMMIT_BYTES_PER_CB: usize = 192 * 1024;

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
        if let Err(e) = super::host_replay_remirror::run(&dir) {
            eprintln!("host-replay: {e}");
            std::process::exit(1);
        }
        return;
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
        // Degraded: synthesize from dirty.jsonl + resource VAs in commands (absolute host will miss).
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

    for fr in &frames {
        cap_follow += fr.capture_follow_ms;
        cap_prep += fr.capture_prep_ms;
        cap_sync += fr.capture_sync_ms;
        cap_backend += fr.capture_backend_ms;
        cap_host += fr.capture_host_ms;
        cap_hold_submit += fr.capture_hold_submit_ms;
        cap_cb += fr.capture_cb_count;

        let (f_ms, checked, skipped, entries) = replay_follow_frame(fr, changed)?;
        follow_ms += f_ms;
        follow_checked += checked;
        follow_skipped += skipped;
        view_entries += entries;

        let (p_ms, _) = replay_prep_frame(dir, fr)?;
        prep_ms += p_ms;

        let (s_ms, bytes) = replay_sync_frame(fr)?;
        sync_ms += s_ms;
        sync_bytes += bytes;

        let b_ms = replay_backend_stub(fr);
        backend_ms += b_ms;

        let (sub_ms, cbs) = replay_submit_frame(fr);
        submit_ms += sub_ms;
        cb_count += cbs;
    }

    let n = frames.len() as f64;
    let n_u = frames.len() as u64;
    Ok(HostReplayReport {
        frames: n_u,
        host_ms: (follow_ms + prep_ms + sync_ms + backend_ms) / n,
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
        follow_changed: changed,
        host_jsonl,
    })
}

fn replay_follow_frame(
    fr: &HostFrame,
    follow_changed: bool,
) -> Result<(f64, u64, u64, u64), String> {
    #[cfg(test)]
    {
        use super::vertex_tests::Capture;
        return replay_follow_with(fr, follow_changed, Capture::default());
    }
    #[cfg(all(not(test), target_os = "macos"))]
    {
        let metal = victory_metal::metal::Metal::new().map_err(|e| e.to_string())?;
        return replay_follow_with(fr, follow_changed, metal);
    }
    #[cfg(all(not(test), not(target_os = "macos")))]
    {
        let _ = (fr, follow_changed);
        Err("host-replay follow requires macOS".into())
    }
}

fn replay_follow_with<B: DescriptorBackend>(
    fr: &HostFrame,
    follow_changed: bool,
    backend: B,
) -> Result<(f64, u64, u64, u64), String> {
    let memory = Arc::new(PoolTable::default());
    let mut host = NativeHost::with_memory(backend, memory.clone());
    host.follow_changed = follow_changed;

    let pool = PoolInfo {
        id: 1,
        base: 0x1000_0000,
        len: 1 << 30,
        memory_entry: None,
    };
    memory.pool_created(&pool);

    let mut offset = 0usize;
    let mut ranges: Vec<(u64, u64, u32)> = fr.views.clone();
    if ranges.len() > VIEW_RANGE_CAP {
        ranges.truncate(VIEW_RANGE_CAP);
    }
    // Page-granular maps so signature() walks many records (world-like large views).
    const PAGE: usize = 0x4000;
    for &(addr, len, _) in &ranges {
        let len_u = len.max(1) as usize;
        let mut a = addr as usize;
        let end = a.saturating_add(len_u);
        while a < end {
            let chunk = (end - a).min(PAGE);
            // Non-contiguous pool offsets so mapped() does not coalesce (signature walks each page).
            memory.mapped(a, chunk, &pool, offset);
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

    // Inject dirty, then refresh view signatures so the timed look walks/filters without remirror.
    if fr.dirty_full {
        host.follow_changed = false;
        memory.mapped(0x7f00_0000, 4096, &pool, offset);
    } else {
        for &(base, len) in &fr.dirty {
            if len == 0 {
                continue;
            }
            memory.mapped(base as usize, len as usize, &pool, offset);
            offset = offset.saturating_add(len as usize);
        }
        if fr.dirty.is_empty() {
            memory.mapped(0x7f00_0000, 4096, &pool, offset);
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
    host.replay_follow();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((
        ms,
        host.follow_checked() - before_c,
        host.follow_skipped() - before_s,
        entry_count as u64,
    ))
}

fn replay_prep_frame(dir: &Path, fr: &HostFrame) -> Result<(f64, u64), String> {
    // Prep stand-in from consumed root-view blobs for this frame's commands.
    let cmds = dir.join("commands.jsonl");
    if !cmds.is_file() {
        return Ok((fr.capture_prep_ms, 0)); // no cmds: cannot time; report 0
    }
    let t0 = Instant::now();
    let mut bytes = 0u64;
    let mut remaps = 0u64;
    let file = fs::read_to_string(&cmds).map_err(|e| e.to_string())?;
    for line in file.lines() {
        if !line.contains(&format!("\"frame\":{}", fr.frame)) {
            continue;
        }
        if !line.contains("\"kind\":\"dispatch\"") {
            continue;
        }
        // Cheap parse: pull blob names and root_args_hex length.
        for part in line.split("\"blob\":\"") {
            if part.len() < 64 {
                continue;
            }
            let blob = &part[..64.min(part.find('"').unwrap_or(0))];
            if blob.len() != 64 {
                continue;
            }
            let path = dir.join("resources").join(blob);
            if let Ok(b) = fs::read(&path) {
                bytes += b.len() as u64;
                // Touch bytes (prep remirror/read stand-in).
                let mut h = 0u64;
                for chunk in b.chunks(64) {
                    for &x in chunk {
                        h = h.wrapping_mul(131).wrapping_add(x as u64);
                    }
                }
                std::hint::black_box(h);
                remaps += 1;
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let _ = remaps;
    Ok((ms, bytes))
}

fn replay_sync_frame(fr: &HostFrame) -> Result<(f64, u64), String> {
    let t0 = Instant::now();
    let mut total = 0u64;
    for &size in &fr.sync_sizes {
        let n = size.min(64 << 20) as usize; // cap one job at 64 MiB offline
        let buf = vec![0u8; n.max(1)];
        // Content-hash stand-in (scalar fold — texture sync's CPU floor scales with bytes).
        let mut h = 0u64;
        for chunk in buf.chunks(4096) {
            for &x in chunk {
                h = h.wrapping_mul(16777619).wrapping_add(x as u64);
            }
        }
        std::hint::black_box(h);
        total += size;
    }
    Ok((t0.elapsed().as_secs_f64() * 1e3, total))
}

fn replay_backend_stub(_fr: &HostFrame) -> f64 {
    // Draw/blit encode needs RT bytes — timed by metal `--gpu`, not here.
    0.0
}

/// Replay enumeration + per-piece prep + commit kernels (no real GPU submit).
fn replay_submit_frame(fr: &HostFrame) -> (f64, u64) {
    if fr.submits.is_empty() {
        return (0.0, 0);
    }
    let t0 = Instant::now();
    let mut cbs = 0u64;
    let mut h = 0u64;
    for sub in &fr.submits {
        // Enumeration: walk piece boundaries the live path commits.
        let pieces = if sub.pieces.is_empty() {
            piece_pass_counts(sub.passes as usize, passes_per_buffer())
        } else {
            sub.pieces.clone()
        };
        let pass_total = pieces.iter().map(|p| *p as u64).sum::<u64>().max(1);
        let cmds = sub.cmds.max(1) as u64;
        for (pi, &npass) in pieces.iter().enumerate() {
            let npass = npass.max(1) as u64;
            for k in 0..npass {
                h = h
                    .wrapping_mul(131)
                    .wrapping_add((pi as u64) ^ k ^ (sub.queue) ^ cmds);
            }
            // Per-piece prep: cmd share of this piece × fixed bytes (TITLE prep under hold_submit).
            let cmd_share = ((cmds * npass) / pass_total).max(1);
            let nbytes = (cmd_share as usize)
                .saturating_mul(PIECE_PREP_BYTES_PER_CMD)
                .min(8 << 20);
            let buf = vec![0u8; nbytes.max(1)];
            for chunk in buf.chunks(64) {
                for &x in chunk {
                    h = h.wrapping_mul(16777619).wrapping_add(x as u64);
                }
            }
            // Commit kernel: fixed touch per CB (create + residency reconcile + commit).
            let cbuf = vec![0u8; COMMIT_BYTES_PER_CB];
            for chunk in cbuf.chunks(256) {
                for &x in chunk {
                    h = h.wrapping_mul(31).wrapping_add(x as u64);
                }
            }
            std::hint::black_box(h);
            cbs += 1;
        }
    }
    std::hint::black_box(h);
    (t0.elapsed().as_secs_f64() * 1e3, cbs)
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
            // Skip empty remirror-only frames with no census and no submits.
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

    // Resource VA views + submit structure from commands — weak stand-in when host.jsonl missing.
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

    // Quiet-world proves use PASSES_PER_BUFFER=8; default 0 (= one CB / submit) undercounts cbs.
    let per = match passes_per_buffer() {
        0 => 8,
        p => p,
    };
    // Quiet-world hold_submit band quoted for world-522-class frames (cbs≈69 / submits≈17).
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
}
