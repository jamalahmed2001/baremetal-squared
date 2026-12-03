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
    let packet = PassPacket {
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
    };
    translate_over_snap(&packet).stream_hash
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
            checked += 1;
            last = a;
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
}
