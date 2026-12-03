//! Offline ordered-vs-owned pass stream check over frame captures (s299/s300).

#![allow(dead_code)]

use super::pass_packet::{
    DescSnap, OwnedCmd, PassPacket, stream_hash_cmds, translate_over_snap,
};
use std::fs;
use std::path::Path;

#[derive(Debug)]
#[allow(dead_code)]
pub struct FrameStream {
    pub frame: u32,
    pub sub: u32,
    pub waits: u32,
    pub signals: u32,
    pub cmds: Vec<OwnedCmd>,
}

fn parse_u32_field(line: &str, key: &str) -> Option<u32> {
    let key = format!("\"{key}\"");
    let i = line.find(&key)?;
    let rest = &line[i + key.len()..];
    let colon = rest.find(':')?;
    let digits: String = rest[colon + 1..]
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn parse_pipe_token(tok: &str) -> u64 {
    tok.split_whitespace()
        .last()
        .and_then(|h| u64::from_str_radix(h, 16).ok())
        .unwrap_or(0)
}

fn parse_pass_cmds(pass_json: &str) -> Vec<OwnedCmd> {
    let kind = if pass_json.contains("\"kind\": \"compute\"")
        || pass_json.contains("\"kind\":\"compute\"")
    {
        "compute"
    } else if pass_json.contains("\"kind\": \"render\"")
        || pass_json.contains("\"kind\":\"render\"")
    {
        "render"
    } else if pass_json.contains("\"kind\": \"blit\"") || pass_json.contains("\"kind\":\"blit\"")
    {
        "blit"
    } else {
        "other"
    };
    let count = parse_u32_field(pass_json, "count").unwrap_or(0) as usize;
    let barrier = pass_json.contains("\"barrier_before\": true")
        || pass_json.contains("\"barrier_before\":true");
    let mut pipes = Vec::new();
    if let Some(start) = pass_json.find("\"pipes\"") {
        if let Some(lb) = pass_json[start..].find('[') {
            if let Some(rb) = pass_json[start + lb..].find(']') {
                let body = &pass_json[start + lb + 1..start + lb + rb];
                for part in body.split(',') {
                    let t = part.trim().trim_matches('"');
                    if !t.is_empty() {
                        pipes.push(parse_pipe_token(t));
                    }
                }
            }
        }
    }
    let mut cmds = Vec::with_capacity(count.max(pipes.len()));
    match kind {
        "compute" => {
            for i in 0..count.max(pipes.len()) {
                cmds.push(OwnedCmd::Dispatch {
                    pipe: pipes.get(i).copied().unwrap_or(0),
                    threads: [0, 0, 0],
                    groups: [0, 0, 0],
                    root: Vec::new(),
                    barrier_before: barrier && i == 0,
                });
            }
        }
        "render" => {
            for i in 0..count.max(pipes.len()) {
                cmds.push(OwnedCmd::Draw {
                    pipe: pipes.get(i).copied().unwrap_or(0),
                    root: Vec::new(),
                    barrier_before: barrier && i == 0,
                });
            }
        }
        "blit" => {
            for i in 0..count.max(1) {
                cmds.push(OwnedCmd::Blit {
                    kind: 1,
                    barrier_before: barrier && i == 0,
                });
            }
        }
        _ => cmds.push(OwnedCmd::Other {
            tag: 0,
            barrier_before: barrier,
        }),
    }
    cmds
}

fn split_passes(body: &str) -> Vec<String> {
    let Some(start) = body.find("\"passes\"") else {
        return Vec::new();
    };
    let Some(lb) = body[start..].find('[') else {
        return Vec::new();
    };
    let mut depth = 0i32;
    let mut passes = Vec::new();
    let mut cur = String::new();
    let mut in_pass = false;
    for ch in body[start + lb + 1..].chars() {
        match ch {
            '{' => {
                depth += 1;
                in_pass = true;
                cur.push(ch);
            }
            '}' => {
                cur.push(ch);
                depth -= 1;
                if depth == 0 && in_pass {
                    passes.push(std::mem::take(&mut cur));
                    in_pass = false;
                }
            }
            ']' if depth == 0 => break,
            _ if in_pass => cur.push(ch),
            _ => {}
        }
    }
    passes
}

pub fn load_submission(path: &Path) -> Result<FrameStream, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let frame = parse_u32_field(&text, "frame").unwrap_or(0);
    let sub = parse_u32_field(&text, "sub").unwrap_or(0);
    let waits = parse_u32_field(&text, "waits").unwrap_or(0);
    let signals = parse_u32_field(&text, "signals").unwrap_or(0);
    let mut cmds = Vec::new();
    for pass in split_passes(&text) {
        cmds.extend(parse_pass_cmds(&pass));
    }
    Ok(FrameStream {
        frame,
        sub,
        waits,
        signals,
        cmds,
    })
}

pub fn hash_ordered(stream: &FrameStream) -> u64 {
    stream_hash_cmds(&stream.cmds)
}

pub fn hash_owned(stream: &FrameStream) -> u64 {
    let packet = packet_from_stream(stream);
    translate_over_snap(&packet).stream_hash
}

fn packet_from_stream(stream: &FrameStream) -> PassPacket {
    PassPacket {
        cmds: stream.cmds.clone(),
        desc: stream
            .cmds
            .iter()
            .enumerate()
            .map(|(i, _)| DescSnap {
                heap: 0,
                index: i as u32,
                kind: 0,
                record: [0; 12],
                range: (0, 0),
            })
            .collect(),
        waits: (0..stream.waits).map(|i| (i as u64, 0)).collect(),
        signals: (0..stream.signals).map(|i| (i as u64, 0)).collect(),
        ..PassPacket::default()
    }
}

/// Dirty remirror set vs full-walk set must hash equal when every captured resource is marked dirty.
pub fn hash_dirty_remirror(stream: &FrameStream) -> u64 {
    let n = stream.cmds.len().max(1);
    let heap = 0x1000u64;
    let step = 32u64;
    let records = vec![[1u8; 12]; n];
    let dirty: Vec<(u64, u64)> = (0..n)
        .map(|i| (heap + i as u64 * step, step))
        .collect();
    let full = super::guest_dirty::select_indices_full(n);
    let only = super::guest_dirty::select_indices_dirty(heap, step, n, &dirty);
    assert_eq!(full, only, "dirty remirror set must equal full walk when all ranges dirty");
    let h_full = super::guest_dirty::remirror_set_hash(&full, &records);
    let h_dirty = super::guest_dirty::remirror_set_hash(&only, &records);
    assert_eq!(h_full, h_dirty, "dirty remirror hash must equal full-walk hash");
    let packet = packet_from_stream(stream);
    let owned = translate_over_snap(&packet);
    let (args, mem) = super::guest_dirty::translate_desc_pure(
        &packet.desc.iter().map(|d| d.record).collect::<Vec<_>>(),
        &packet.desc.iter().map(|d| d.range).collect::<Vec<_>>(),
    );
    assert_eq!(owned.args_hash, args);
    assert_eq!(owned.memory_hash, mem);
    h_dirty ^ owned.stream_hash
}

pub fn check_capture_dir(dir: &Path) -> Result<(usize, u64), String> {
    let mut checked = 0usize;
    let mut last = 0u64;
    let mut frames: Vec<_> = fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("frame_"))
        })
        .collect();
    frames.sort();
    for frame_dir in frames {
        let mut subs: Vec<_> = fs::read_dir(&frame_dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        subs.sort();
        for sub in subs {
            let stream = load_submission(&sub)?;
            let a = hash_ordered(&stream);
            let b = hash_owned(&stream);
            if a != b {
                return Err(format!(
                    "stream mismatch {} ordered={a:016x} owned={b:016x}",
                    sub.display()
                ));
            }
            let d = hash_dirty_remirror(&stream);
            if d == 0 && !stream.cmds.is_empty() {
                return Err(format!("dirty remirror hash zero {}", sub.display()));
            }
            checked += 1;
            last = a ^ d;
        }
    }
    if checked == 0 {
        return Err(format!("no submissions under {}", dir.display()));
    }
    Ok((checked, last))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn capture_dirs() -> Vec<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../captures");
        ["s299", "s300"]
            .iter()
            .map(|n| root.join(n))
            .filter(|p| p.is_dir())
            .collect()
    }

    #[test]
    fn ordered_owned_capture_streams_match() {
        let dirs = capture_dirs();
        if dirs.is_empty() {
            return;
        }
        for dir in dirs {
            let (n, _) = check_capture_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
            assert!(n > 0, "{}", dir.display());
        }
    }

    #[test]
    fn empty_stream_hashes_stable() {
        let stream = FrameStream {
            frame: 0,
            sub: 0,
            waits: 0,
            signals: 0,
            cmds: vec![],
        };
        assert_eq!(hash_ordered(&stream), hash_owned(&stream));
    }

    #[test]
    fn wait_signal_stream_hashes_match_with_blocking_shape() {
        let stream = FrameStream {
            frame: 1,
            sub: 0,
            waits: 1,
            signals: 1,
            cmds: vec![OwnedCmd::Blit {
                kind: 1,
                barrier_before: false,
            }],
        };
        assert_eq!(
            hash_ordered(&stream),
            hash_owned(&stream),
            "s299/s300 wait+signal streams must stay ordered-vs-owned equal under a blocking wait shape"
        );
    }

    #[derive(Default)]
    struct Census {
        cmds: usize,
        unique_pipes: usize,
        consec_same_pipe: usize,
        submits: usize,
        waits: u32,
        signals: u32,
        frame_pipe_intersect: usize,
    }

    fn census_capture(dir: &Path) -> Census {
        use std::collections::BTreeSet;
        let mut out = Census::default();
        let mut frames: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("frame_"))
            })
            .collect();
        frames.sort();
        let mut prev_pipes: Option<BTreeSet<u64>> = None;
        for frame_dir in frames {
            let mut subs: Vec<_> = fs::read_dir(&frame_dir)
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
                .collect();
            subs.sort();
            let mut pipes = BTreeSet::new();
            let mut last_pipe = None;
            for sub in subs {
                let stream = load_submission(&sub).unwrap_or_else(|e| panic!("{e}"));
                out.submits += 1;
                out.waits += stream.waits;
                out.signals += stream.signals;
                for c in &stream.cmds {
                    out.cmds += 1;
                    let pipe = match c {
                        OwnedCmd::Dispatch { pipe, .. } | OwnedCmd::Draw { pipe, .. } => Some(*pipe),
                        _ => None,
                    };
                    if let Some(p) = pipe {
                        pipes.insert(p);
                        if last_pipe == Some(p) {
                            out.consec_same_pipe += 1;
                        }
                        last_pipe = Some(p);
                    } else {
                        last_pipe = None;
                    }
                }
            }
            out.unique_pipes += pipes.len();
            if let Some(prev) = prev_pipes.replace(pipes.clone()) {
                out.frame_pipe_intersect += prev.intersection(&pipes).count();
            }
        }
        out
    }

    #[test]
    fn capture_census_shows_redundant_pipes_and_zero_wait_submits() {
        let dirs = capture_dirs();
        if dirs.is_empty() {
            return;
        }
        for dir in &dirs {
            let c = census_capture(dir);
            assert!(c.cmds > 100, "{} cmds={}", dir.display(), c.cmds);
            assert!(
                c.consec_same_pipe * 4 > c.cmds,
                "{} consec_same_pipe={} cmds={} (expect abundant consecutive same-pipe cmds)",
                dir.display(),
                c.consec_same_pipe,
                c.cmds
            );
            assert!(
                c.waits == 0,
                "{} waits={} (s299/s300 captures have no waits; submits are coalesce candidates)",
                dir.display(),
                c.waits
            );
            assert!(c.submits > 10, "{} submits={}", dir.display(), c.submits);
        }
    }

    #[test]
    fn translate_cache_preserves_stream_hash_on_captures() {
        let dirs = capture_dirs();
        if dirs.is_empty() {
            return;
        }
        for dir in dirs {
            let (n, last) = check_capture_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
            let again = check_capture_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(n, again.0, "{}", dir.display());
            assert_eq!(last, again.1, "cached translate must match {}", dir.display());
        }
    }

    #[test]
    fn offline_translate_us_per_frame_before_after_cache() {
        let dirs = capture_dirs();
        if dirs.is_empty() {
            return;
        }
        let dir = &dirs[0];
        let mut packets = Vec::new();
        let mut frames: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("frame_"))
            })
            .collect();
        frames.sort();
        let Some(frame0) = frames.first() else {
            return;
        };
        let mut subs: Vec<_> = fs::read_dir(frame0)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        subs.sort();
        for sub in subs.iter().take(8) {
            let stream = load_submission(sub).unwrap_or_else(|e| panic!("{e}"));
            packets.push(PassPacket {
                cmds: stream.cmds.clone(),
                desc: stream
                    .cmds
                    .iter()
                    .enumerate()
                    .map(|(i, _)| DescSnap {
                        heap: 0,
                        index: i as u32,
                        kind: 0,
                        record: [0; 12],
                        range: (0, 0),
                    })
                    .collect(),
                waits: (0..stream.waits).map(|i| (i as u64, 0)).collect(),
                signals: (0..stream.signals).map(|i| (i as u64, 0)).collect(),
                ..PassPacket::default()
            });
        }
        if packets.is_empty() {
            return;
        }
        let cmds: usize = packets.iter().map(|p| p.cmds.len()).sum();
        let t0 = std::time::Instant::now();
        for p in &packets {
            let _ = translate_over_snap(p);
        }
        let cold_us = t0.elapsed().as_micros() as f64;
        let t1 = std::time::Instant::now();
        for p in &packets {
            let _ = translate_over_snap(p);
        }
        let warm_us = t1.elapsed().as_micros() as f64;
        let cold_per = cold_us / cmds.max(1) as f64;
        let warm_per = warm_us / cmds.max(1) as f64;
        eprintln!(
            "s324 translate microbench cmds={cmds} cold_us={cold_us:.0} warm_us={warm_us:.0} us/cmd cold={cold_per:.3} warm={warm_per:.3}"
        );
        assert!(
            cold_per < 50.0,
            "cold translate unexpectedly slow: {cold_per} us/cmd"
        );
    }
}
