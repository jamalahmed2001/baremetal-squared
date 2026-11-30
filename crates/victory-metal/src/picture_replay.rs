//! Offline picture arbiter: render captured draws through `submit_passes`, read back the
//! colour target, and MAD-diff against `presents/<frame>.bgra`.

use crate::gfx::Texture;
use crate::metal::Metal;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use victory_backend::backend::{ComputeBackend, HeapAccess, Heaps, RootArgs};
use victory_backend::resources::*;

const SOLID_GREEN: &str = "picture:solid-green";

#[derive(Clone, Debug)]
struct RtRef {
    id: u32,
    format: String,
    w: usize,
    h: usize,
    blob: String,
}

#[derive(Clone, Debug)]
struct DrawPic {
    frame: u64,
    pipe: String,
    call: String,
    colors: Vec<RtRef>,
    heap: bool,
    indirect: bool,
}

#[derive(Clone, Debug)]
pub struct FrameDiff {
    pub frame: u64,
    pub mad: f64,
    pub max: u8,
    pub changed_frac: f64,
    pub rendered: bool,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct PictureReport {
    pub frames: u64,
    pub draws: u64,
    pub rendered: u64,
    pub skipped_heap: u64,
    pub skipped_indirect: u64,
    pub skipped_no_rt: u64,
    pub skipped_shader: u64,
    pub diffs: Vec<FrameDiff>,
}

pub fn run(args: &[String]) {
    let mut dir = None;
    let mut compare = None;
    let mut frame_lo = None;
    let mut frame_hi = None;
    let mut encode_draws = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--picture" => {}
            "--compare-presents" => {
                i += 1;
                compare = args.get(i).map(PathBuf::from);
            }
            "--no-encode-draws" => encode_draws = false,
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
            s if !s.starts_with('-') && dir.is_none() => dir = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown --picture arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let Some(dir) = dir else {
        eprintln!(
            "usage: victory-metal --replay <dir> --picture [--frames A-B] [--compare-presents other] [--no-encode-draws]"
        );
        std::process::exit(2);
    };
    if let Some(other) = compare {
        match compare_present_dirs(&dir, &other, frame_lo, frame_hi) {
            Ok(diffs) => print_compare(&dir, &other, &diffs),
            Err(e) => {
                eprintln!("compare-presents failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    match replay_picture(&dir, frame_lo, frame_hi, encode_draws) {
        Ok(r) => print_picture(&r),
        Err(e) => {
            eprintln!("picture replay failed: {e}");
            std::process::exit(1);
        }
    }
}

fn print_picture(r: &PictureReport) {
    println!("picture replay:");
    println!(
        "  draws={} rendered={} skipped_heap={} skipped_indirect={} skipped_no_rt={} skipped_shader={}",
        r.draws, r.rendered, r.skipped_heap, r.skipped_indirect, r.skipped_no_rt, r.skipped_shader
    );
    for d in &r.diffs {
        println!(
            "  frame={} mad={:.3} max={} changed_frac={:.4} rendered={} {}",
            d.frame, d.mad, d.max, d.changed_frac, d.rendered, d.note
        );
    }
    if !r.diffs.is_empty() {
        let mads: Vec<f64> = r.diffs.iter().map(|d| d.mad).collect();
        let mean = mads.iter().sum::<f64>() / mads.len() as f64;
        let strong = mads.iter().filter(|&&m| m > 5.0).count();
        let near = mads.iter().filter(|&&m| m < 1.0).count();
        println!(
            "  summary: frames={} mad_mean={:.3} strong_mad_gt5={}/{} near_identical_lt1={}/{}",
            r.diffs.len(),
            mean,
            strong,
            r.diffs.len(),
            near,
            r.diffs.len()
        );
    }
}

fn print_compare(a: &Path, b: &Path, diffs: &[FrameDiff]) {
    println!("present compare: a={} b={}", a.display(), b.display());
    for d in diffs {
        println!(
            "  frame={} mad={:.3} max={} changed_frac={:.4} {}",
            d.frame, d.mad, d.max, d.changed_frac, d.note
        );
    }
    if !diffs.is_empty() {
        let mads: Vec<f64> = diffs.iter().map(|d| d.mad).collect();
        let mean = mads.iter().sum::<f64>() / mads.len() as f64;
        let strong = mads.iter().filter(|&&m| m > 5.0).count();
        println!(
            "  summary: frames={} mad_mean={:.3} strong_mad_gt5={}/{}",
            diffs.len(),
            mean,
            strong,
            diffs.len()
        );
    }
}

pub fn compare_present_dirs(
    a: &Path,
    b: &Path,
    lo: Option<u64>,
    hi: Option<u64>,
) -> Result<Vec<FrameDiff>, String> {
    let pa = a.join("presents");
    let pb = if b.join("presents").is_dir() {
        b.join("presents")
    } else {
        b.to_path_buf()
    };
    let mut frames = Vec::new();
    for ent in fs::read_dir(&pa).map_err(|e| e.to_string())? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if !s.ends_with(".bgra") {
            continue;
        }
        let Ok(frame) = s.trim_end_matches(".bgra").parse::<u64>() else {
            continue;
        };
        if let (Some(lo), Some(hi)) = (lo, hi) {
            if frame < lo || frame > hi {
                continue;
            }
        }
        frames.push(frame);
    }
    frames.sort_unstable();
    let mut out = Vec::new();
    for frame in frames {
        let aa = load_present(&pa, frame)?;
        let bb = match load_present(&pb, frame) {
            Ok(v) => v,
            Err(e) => {
                out.push(FrameDiff {
                    frame,
                    mad: 255.0,
                    max: 255,
                    changed_frac: 1.0,
                    rendered: false,
                    note: format!("missing in b: {e}"),
                });
                continue;
            }
        };
        if aa.0 != bb.0 || aa.1 != bb.1 {
            out.push(FrameDiff {
                frame,
                mad: 255.0,
                max: 255,
                changed_frac: 1.0,
                rendered: false,
                note: format!("size {}x{} vs {}x{}", aa.0, aa.1, bb.0, bb.1),
            });
            continue;
        }
        let (mad, max, frac) = mad_bgra(&aa.2, &bb.2);
        out.push(FrameDiff {
            frame,
            mad,
            max,
            changed_frac: frac,
            rendered: false,
            note: String::new(),
        });
    }
    Ok(out)
}

fn load_present(dir: &Path, frame: u64) -> Result<(usize, usize, Vec<u8>), String> {
    let meta_path = dir.join(format!("{frame}.json"));
    let bgra_path = dir.join(format!("{frame}.bgra"));
    let bytes = fs::read(&bgra_path).map_err(|e| format!("{}: {e}", bgra_path.display()))?;
    let (w, h) = if meta_path.is_file() {
        let meta = fs::read_to_string(&meta_path).map_err(|e| e.to_string())?;
        let w = json_u64(&meta, "width").or_else(|| json_u64(&meta, "w")).unwrap_or(0) as usize;
        let h = json_u64(&meta, "height").or_else(|| json_u64(&meta, "h")).unwrap_or(0) as usize;
        (w, h)
    } else {
        (0, 0)
    };
    let (w, h) = if w > 0 && h > 0 {
        (w, h)
    } else if bytes.len() == 1920 * 1080 * 4 {
        (1920, 1080)
    } else {
        let n = bytes.len() / 4;
        let side = (n as f64).sqrt() as usize;
        if side * side == n {
            (side, side)
        } else {
            return Err(format!("cannot infer size for {frame} ({} bytes)", bytes.len()));
        }
    };
    Ok((w, h, bytes))
}

pub fn mad_bgra(a: &[u8], b: &[u8]) -> (f64, u8, f64) {
    let n = a.len().min(b.len()) / 4;
    if n == 0 {
        return (0.0, 0, 0.0);
    }
    let mut total = 0u64;
    let mut mx = 0u8;
    let mut changed = 0u64;
    for i in 0..n {
        let o = i * 4;
        let d0 = a[o].abs_diff(b[o]);
        let d1 = a[o + 1].abs_diff(b[o + 1]);
        let d2 = a[o + 2].abs_diff(b[o + 2]);
        total += u64::from(d0) + u64::from(d1) + u64::from(d2);
        mx = mx.max(d0).max(d1).max(d2);
        if u32::from(d0) + u32::from(d1) + u32::from(d2) > 24 {
            changed += 1;
        }
    }
    (total as f64 / (n as f64 * 3.0), mx, changed as f64 / n as f64)
}

fn replay_picture(
    dir: &Path,
    lo: Option<u64>,
    hi: Option<u64>,
    encode_draws: bool,
) -> Result<PictureReport, String> {
    let draws = load_picture_draws(&dir.join("commands.jsonl"))?;
    let draws: Vec<_> = draws
        .into_iter()
        .filter(|d| match (lo, hi) {
            (Some(a), Some(b)) => d.frame >= a && d.frame <= b,
            _ => true,
        })
        .collect();
    let metal = Metal::new().map_err(|e| e.to_string())?;
    let queue = metal.create_queue().map_err(|e| e.to_string())?;
    let fence = metal.create_fence(0).map_err(|e| e.to_string())?;
    let solid = metal.picture_solid_green_pipeline()?;

    let mut skipped_heap = 0u64;
    let mut skipped_indirect = 0u64;
    let mut skipped_no_rt = 0u64;
    let mut skipped_shader = 0u64;
    let mut rendered = 0u64;
    let mut textures: HashMap<u32, (Texture, String, usize, usize)> = HashMap::new();
    let mut by_frame: HashMap<u64, Vec<&DrawPic>> = HashMap::new();
    for d in &draws {
        by_frame.entry(d.frame).or_default().push(d);
    }
    let mut frames: Vec<u64> = by_frame.keys().copied().collect();
    frames.sort_unstable();
    // Also include present-only frames in the window.
    if let Ok(ents) = fs::read_dir(dir.join("presents")) {
        for ent in ents.flatten() {
            let s = ent.file_name().to_string_lossy().into_owned();
            if let Some(stem) = s.strip_suffix(".bgra") {
                if let Ok(f) = stem.parse::<u64>() {
                    if match (lo, hi) {
                        (Some(a), Some(b)) => f >= a && f <= b,
                        _ => true,
                    } {
                        by_frame.entry(f).or_default();
                        if !frames.contains(&f) {
                            frames.push(f);
                        }
                    }
                }
            }
        }
        frames.sort_unstable();
        frames.dedup();
    }

    let mut diffs = Vec::new();
    let mut signal = 1u64;
    for frame in frames {
        let frame_draws = by_frame.get(&frame).cloned().unwrap_or_default();
        let mut last_rt: Option<u32> = None;
        let mut frame_rendered = false;
        let mut note = String::new();
        for d in &frame_draws {
            if d.heap {
                skipped_heap += 1;
                note = "heap draw skipped".into();
                continue;
            }
            if d.indirect {
                skipped_indirect += 1;
                continue;
            }
            let Some(rt) = d.colors.first() else {
                skipped_no_rt += 1;
                continue;
            };
            ensure_rt(&metal, dir, &mut textures, rt)?;
            let (tex, fmt, w, h) = textures.get(&rt.id).unwrap();
            let _ = (fmt, w, h);
            if !encode_draws {
                skipped_shader += 1;
                note = "encode disabled".into();
                continue;
            }
            let pipeline = if d.pipe == SOLID_GREEN {
                &solid
            } else {
                skipped_shader += 1;
                note = format!("no offline PSO for {}", d.pipe);
                continue;
            };
            let call = parse_arrays_call(&d.call).unwrap_or(DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            let clear = if last_rt != Some(rt.id) {
                Some([0.0, 0.0, 0.0, 1.0])
            } else {
                None
            };
            last_rt = Some(rt.id);
            let draw = Draw {
                pipeline,
                topology: Topology::Triangles,
                state: DrawState::default(),
                root: RootArgs::default(),
                fragment_root: None,
                object_root: None,
                heaps: Heaps::default(),
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    ranges: &[],
                },
                resources: vec![],
                vertex_buffers: vec![],
                index_buffer: None,
                call,
                indirect: None,
                count: None,
            };
            let pass = Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear,
                }],
                depth: None,
                draws: vec![draw],
            });
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[pass],
                        signals: &[(&fence, signal)],
                    },
                )
                .map_err(|e| format!("submit: {e:?}"))?;
            if !metal.wait(&fence, signal, 30_000) {
                return Err(format!("fence timeout frame={frame}"));
            }
            signal += 1;
            rendered += 1;
            frame_rendered = true;
            if note.starts_with("no offline") {
                note.clear();
            }
        }

        let present_path = dir.join("presents").join(format!("{frame}.bgra"));
        if !present_path.is_file() {
            continue;
        }
        let (pw, ph, present) = load_present(&dir.join("presents"), frame)?;
        let got = if let Some(id) = last_rt {
            let (tex, _fmt, w, h) = textures.get(&id).unwrap();
            let mut rgba = vec![0u8; w * h * 4];
            metal.read_texture(tex, 0, 0, &mut rgba, w * 4, w * h * 4);
            // Host RTs are RGBA; presents are BGRA.
            for px in rgba.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
            if *w != pw || *h != ph {
                // Nearest: compare overlapping prefix if sizes match byte length.
                if rgba.len() != present.len() {
                    note = format!("rt {}x{} vs present {}x{}", w, h, pw, ph);
                }
            }
            rgba
        } else {
            // No draw rendered: black frame of present size.
            note = if note.is_empty() {
                "no drawable RT".into()
            } else {
                note
            };
            vec![0u8; present.len()]
        };
        let cmp_len = got.len().min(present.len());
        let (mad, max, frac) = mad_bgra(&got[..cmp_len], &present[..cmp_len]);
        diffs.push(FrameDiff {
            frame,
            mad,
            max,
            changed_frac: frac,
            rendered: frame_rendered,
            note,
        });
    }

    Ok(PictureReport {
        frames: diffs.len() as u64,
        draws: draws.len() as u64,
        rendered,
        skipped_heap,
        skipped_indirect,
        skipped_no_rt,
        skipped_shader,
        diffs,
    })
}

fn ensure_rt(
    metal: &Metal,
    dir: &Path,
    textures: &mut HashMap<u32, (Texture, String, usize, usize)>,
    rt: &RtRef,
) -> Result<(), String> {
    if textures.contains_key(&rt.id) {
        return Ok(());
    }
    let format = parse_format(&rt.format).unwrap_or(Format::Rgba8Unorm);
    let mut desc = TextureDesc::d2(format, rt.w.max(1), rt.h.max(1));
    desc.render_target = true;
    let tex = metal.create_texture(&desc).map_err(|e| e.to_string())?;
    if !rt.blob.is_empty() {
        let path = dir.join("resources").join(&rt.blob);
        if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
            let row = format.row_bytes(rt.w.max(1));
            if bytes.len() >= row * rt.h {
                metal.upload_texture(&tex, 0, 0, &bytes[..row * rt.h], row, row * rt.h);
            }
        }
    }
    textures.insert(rt.id, (tex, rt.format.clone(), rt.w, rt.h));
    Ok(())
}

fn parse_arrays_call(s: &str) -> Option<DrawCall> {
    let rest = s.strip_prefix("arrays:")?;
    let mut parts = rest.split(':');
    Some(DrawCall::Arrays {
        vertex_count: parts.next()?.parse().ok()?,
        instance_count: parts.next()?.parse().ok()?,
        first_vertex: parts.next()?.parse().ok()?,
        first_instance: parts.next()?.parse().ok()?,
    })
}

fn parse_format(s: &str) -> Option<Format> {
    use Format::*;
    Some(match s {
        "Rgba8Unorm" => Rgba8Unorm,
        "Rgba8UnormSrgb" => Rgba8UnormSrgb,
        "Bgra8Unorm" => Bgra8Unorm,
        "Bgra8UnormSrgb" => Bgra8UnormSrgb,
        _ => return None,
    })
}

fn load_picture_draws(path: &Path) -> Result<Vec<DrawPic>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.contains("\"kind\":\"draw\"") {
            continue;
        }
        let frame = json_u64(line, "frame").unwrap_or(0);
        let pipe = json_str(line, "pipe").unwrap_or_else(|| "draw".into());
        let call = json_str(line, "call").unwrap_or_default();
        let heap = line.contains("\"heap\":true");
        let indirect = line.contains("\"indirect\":true");
        let colors = parse_colors(line);
        out.push(DrawPic {
            frame,
            pipe,
            call,
            colors,
            heap,
            indirect,
        });
    }
    Ok(out)
}

fn parse_colors(line: &str) -> Vec<RtRef> {
    let Some(start) = line.find("\"colors\":[") else {
        return Vec::new();
    };
    let rest = &line[start + 10..];
    let Some(end) = rest.find(']') else {
        return Vec::new();
    };
    let body = &rest[..end];
    let mut out = Vec::new();
    for part in body.split("},{") {
        let p = part.trim_start_matches('{').trim_end_matches('}');
        if p.is_empty() {
            continue;
        }
        let id = json_u64(p, "id").unwrap_or(0) as u32;
        let format = json_str(p, "format").unwrap_or_else(|| "Rgba8Unorm".into());
        let w = json_u64(p, "w").unwrap_or(0) as usize;
        let h = json_u64(p, "h").unwrap_or(0) as usize;
        let blob = json_str(p, "blob").unwrap_or_default();
        out.push(RtRef {
            id,
            format,
            w,
            h,
            blob,
        });
    }
    out
}

fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let i = s.find(&pat)?;
    let rest = &s[i + pat.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn json_u64(s: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)?;
    let rest = s[i + pat.len()..].trim_start();
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    num.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("victory-picture-{tag}-{n}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("presents")).unwrap();
        fs::create_dir_all(dir.join("resources")).unwrap();
        dir
    }

    fn write_fixture(dir: &Path, green_present: bool) {
        let w = 4usize;
        let h = 4usize;
        // Black RT load blob (RGBA).
        let black = vec![0u8; w * h * 4];
        let blob = "rt_black";
        fs::write(dir.join("resources").join(blob), &black).unwrap();
        let cmd = format!(
            "{{\"frame\":1,\"i\":0,\"kind\":\"draw\",\"pipe\":\"{SOLID_GREEN}\",\"topology\":\"Triangles\",\"call\":\"arrays:3:1:0:0\",\"viewport\":null,\"scissor\":null,\"stencil_ref\":0,\"blend_factor\":[0,0,0,0],\"root_args_hex\":\"\",\"fragment_root_hex\":null,\"views\":[],\"colors\":[{{\"id\":1,\"format\":\"Rgba8Unorm\",\"w\":{w},\"h\":{h},\"len\":{},\"blob\":\"{blob}\"}}],\"depth\":null,\"vertex\":[],\"index\":null,\"heap\":false,\"indirect\":false}}\n",
            black.len()
        );
        fs::write(dir.join("commands.jsonl"), cmd).unwrap();
        fs::write(
            dir.join("manifest.json"),
            r#"{"version":2,"start":1,"count":1,"frames":1,"dispatches":0,"draws":1,"dump_fraction":1.0,"substrates":["picture"]}"#,
        )
        .unwrap();
        let mut present = vec![0u8; w * h * 4];
        if green_present {
            for px in present.chunks_exact_mut(4) {
                // BGRA green
                px[0] = 0;
                px[1] = 255;
                px[2] = 0;
                px[3] = 255;
            }
        }
        fs::write(dir.join("presents/1.bgra"), &present).unwrap();
        fs::write(
            dir.join("presents/1.json"),
            format!(r#"{{"width":{w},"height":{h},"hash":"x"}}"#),
        )
        .unwrap();
    }

    #[test]
    fn picture_replay_matches_green_present_when_draws_encoded() {
        let dir = temp_dir("ok");
        write_fixture(&dir, true);
        let r = replay_picture(&dir, None, None, true).expect("replay");
        assert_eq!(r.rendered, 1);
        assert_eq!(r.diffs.len(), 1);
        assert!(
            r.diffs[0].mad < 1.0,
            "expected near-identical, mad={}",
            r.diffs[0].mad
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn picture_replay_flags_black_when_draws_not_encoded() {
        let dir = temp_dir("bad");
        write_fixture(&dir, true);
        let r = replay_picture(&dir, None, None, false).expect("replay");
        assert_eq!(r.rendered, 0);
        assert_eq!(r.diffs.len(), 1);
        assert!(
            r.diffs[0].mad > 5.0,
            "expected strong difference without draws, mad={}",
            r.diffs[0].mad
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn present_compare_flags_black_vs_green() {
        let a = temp_dir("cmp-a");
        let b = temp_dir("cmp-b");
        write_fixture(&a, true);
        write_fixture(&b, false);
        let diffs = compare_present_dirs(&a, &b, None, None).unwrap();
        assert_eq!(diffs.len(), 1);
        assert!(diffs[0].mad > 5.0, "mad={}", diffs[0].mad);
        let _ = fs::remove_dir_all(&a);
        let _ = fs::remove_dir_all(&b);
    }

    #[test]
    fn mad_bgra_identical_is_zero() {
        let px = [0u8, 255, 0, 255, 1, 2, 3, 255];
        let (m, mx, f) = mad_bgra(&px, &px);
        assert_eq!(m, 0.0);
        assert_eq!(mx, 0);
        assert_eq!(f, 0.0);
    }
}
