//! `cargo xtask picture-diff`: compares two folders of target dumps frame by frame (#59).
//! Computes luma SSIM (<= 512 px a side) and max channel-mean shift; prints names and numbers only.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub struct Limits {
    pub min_ssim: f64,
    pub max_shift: f64,
    pub allow_missing: bool,
}

/// Reads a binary PPM (`P6`, 8-bit, no comments): width, height and RGB bytes.
fn parse_ppm(bytes: &[u8]) -> Result<(usize, usize, &[u8])> {
    if !bytes.starts_with(b"P6") || !bytes.get(2).is_some_and(u8::is_ascii_whitespace) {
        bail!("not a binary PPM (P6)");
    }
    let (mut fields, mut at) = ([0usize; 3], 2);
    for f in &mut fields {
        if !bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            bail!("PPM header");
        }
        while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        let n = bytes[at..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        *f = std::str::from_utf8(&bytes[at..at + n])?
            .parse()
            .context("PPM header")?;
        at += n;
    }
    let [w, h, max] = fields;
    if w == 0 || h == 0 {
        bail!("PPM has zero dimension ({w}x{h})");
    }
    if max != 255 {
        bail!("PPM with {max} levels a channel (only 255 is read)");
    }
    if !bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
        bail!("PPM header missing whitespace before pixels");
    }
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .context("PPM size")?;
    let rgb = bytes
        .get(at + 1..at + 1 + len)
        .context("PPM shorter than its header says")?;
    Ok((w, h, rgb))
}

struct Frame {
    size: (usize, usize),
    shrunk: (usize, usize),
    luma: Vec<f64>,
    mean: [f64; 3],
}

fn frame(iw: usize, ih: usize, rgb: &[u8]) -> Frame {
    let f = iw.max(ih).div_ceil(512).max(1);
    let (w, h) = ((iw / f).max(1), (ih / f).max(1));
    let (mut luma, mut count, mut sum) = (vec![0f64; w * h], vec![0u32; w * h], [0f64; 3]);
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let idx = (i / iw / f).min(h - 1) * w + (i % iw / f).min(w - 1);
        luma[idx] += 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
        count[idx] += 1;
        for c in 0..3 {
            sum[c] += f64::from(p[c]);
        }
    }
    for (l, n) in luma.iter_mut().zip(&count) {
        *l /= f64::from((*n).max(1));
    }
    let n = (iw * ih).max(1) as f64;
    Frame {
        size: (iw, ih),
        shrunk: (w, h),
        luma,
        mean: sum.map(|s| s / n / 255.0),
    }
}

fn ssim(w: usize, h: usize, a: &[f64], b: &[f64]) -> f64 {
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let ((ww, wh), mut total, mut windows) = ((w.min(8), h.min(8)), 0.0, 0usize);
    let n = (ww * wh) as f64;
    for y0 in (0..=h - wh).step_by(4) {
        for x0 in (0..=w - ww).step_by(4) {
            let px = || (y0..y0 + wh).flat_map(move |y| (x0..x0 + ww).map(move |x| y * w + x));
            let (ma, mb) = (
                px().map(|i| a[i]).sum::<f64>() / n,
                px().map(|i| b[i]).sum::<f64>() / n,
            );
            let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
            for i in px() {
                va += (a[i] - ma) * (a[i] - ma);
                vb += (b[i] - mb) * (b[i] - mb);
                cov += (a[i] - ma) * (b[i] - mb);
            }
            let (va, vb, cov) = (va / n, vb / n, cov / n);
            total += ((2.0 * ma * mb + C1) * (2.0 * cov + C2))
                / ((ma * ma + mb * mb + C1) * (va + vb + C2));
            windows += 1;
        }
    }
    total / windows.max(1) as f64
}

fn compare(a: &Frame, b: &Frame) -> Result<(f64, f64), String> {
    if a.size != b.size {
        return Err(format!(
            "size changed: {}x{} -> {}x{}",
            a.size.0, a.size.1, b.size.0, b.size.1
        ));
    }
    let shift = (0..3)
        .map(|c| (a.mean[c] - b.mean[c]).abs())
        .fold(0.0, f64::max);
    Ok((ssim(a.shrunk.0, a.shrunk.1, &a.luma, &b.luma), shift))
}

/// Strips `t<digits>_` from target-dump names; leaves other names untouched.
fn key(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix('t')
        && let Some((n, tail)) = rest.split_once('_')
        && !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
    {
        tail
    } else {
        name
    }
}

/// Fallback key for unmatched target dumps (`<sec>_<hexaddr>[_<suffix>].ppm`).
fn loose_key(name: &str, f: &Frame) -> Option<String> {
    let parts: Vec<&str> = key(name).trim_end_matches(".ppm").split('_').collect();
    let (sec, addr) = (*parts.first()?, *parts.get(1)?);
    let ok = !sec.is_empty()
        && sec.bytes().all(|b| b.is_ascii_digit())
        && !addr.is_empty()
        && addr.bytes().all(|b| b.is_ascii_hexdigit());
    if !ok {
        return None;
    }
    let suffix = parts.get(2..).map(|s| s.join("_")).unwrap_or_default();
    Some(format!("{sec}_{suffix}_{}x{}", f.size.0, f.size.1))
}

/// Loads `.ppm` files in `dir`, keeping original names whenever stripped keys collide.
fn dumps(dir: &Path) -> Result<BTreeMap<String, Frame>> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.ends_with(".ppm")
        {
            entries.push((name.to_owned(), path));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (orig, _) in &entries {
        *counts.entry(key(orig)).or_default() += 1;
    }
    let fallbacks: BTreeSet<&str> = entries
        .iter()
        .filter(|(o, _)| counts[key(o)] > 1)
        .map(|(o, _)| o.as_str())
        .collect();
    let mut found = BTreeMap::new();
    for (orig, path) in &entries {
        let k = key(orig);
        let out_key = if counts[k] > 1 || fallbacks.contains(k) {
            orig
        } else {
            k
        }
        .to_owned();
        let bytes = std::fs::read(path)?;
        let (w, h, rgb) = parse_ppm(&bytes).with_context(|| format!("{}", path.display()))?;
        if found.insert(out_key.clone(), frame(w, h, rgb)).is_some() {
            bail!("duplicate dump key {out_key} in {}", dir.display());
        }
    }
    Ok(found)
}

/// Pairs two dump folders, prints per-frame scores and a summary, and returns the flagged count.
pub fn run(reference: &Path, candidate: &Path, limits: &Limits) -> Result<usize> {
    let (mut refs, mut cands) = (dumps(reference)?, dumps(candidate)?);
    if refs.is_empty() {
        bail!("no .ppm dumps in {}", reference.display());
    }
    if cands.is_empty() {
        bail!("no .ppm dumps in {}", candidate.display());
    }
    let mut pairs: Vec<(String, Frame, Frame)> = Vec::new();
    for name in refs.keys().cloned().collect::<Vec<_>>() {
        if let Some(c) = cands.remove(&name) {
            pairs.push((name.clone(), refs.remove(&name).expect("listed"), c));
        }
    }
    let group = |m: &BTreeMap<String, Frame>| {
        let mut g: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (n, img) in m {
            if let Some(k) = loose_key(n, img) {
                g.entry(k).or_default().push(n.clone());
            }
        }
        g
    };
    let cand_groups = group(&cands);
    for (loose, names) in group(&refs) {
        if let ([r], Some([c])) = (names.as_slice(), cand_groups.get(&loose).map(Vec::as_slice)) {
            let (ri, ci) = (
                refs.remove(r).expect("listed"),
                cands.remove(c).expect("listed"),
            );
            pairs.push((format!("{r} ~ {c}"), ri, ci));
        }
    }
    let mut flagged = 0;
    for (name, r, c) in &pairs {
        match compare(r, c) {
            Ok((s, shift)) => {
                let bad = s < limits.min_ssim || shift > limits.max_shift;
                flagged += usize::from(bad);
                println!(
                    "{} ssim={s:.4} shift={shift:.4} {name}",
                    if bad { "FLAG" } else { "ok  " }
                );
            }
            Err(why) => {
                flagged += 1;
                println!("FLAG {why} {name}");
            }
        }
    }
    let missing = refs.len() + cands.len();
    for (side, m) in [("reference", &refs), ("candidate", &cands)] {
        let tag = if limits.allow_missing { "note" } else { "FLAG" };
        for name in m.keys() {
            println!("{tag} only in the {side}: {name}");
        }
    }
    if !limits.allow_missing {
        flagged += missing;
    }
    println!(
        "{} frames compared, {missing} on one side only, {flagged} flagged (min ssim {}, max shift {})",
        pairs.len(),
        limits.min_ssim,
        limits.max_shift
    );
    Ok(flagged)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ppm(w: usize, h: usize, px: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for y in 0..h {
            for x in 0..w {
                out.extend(px(x, y));
            }
        }
        out
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "baremetal-picture-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_ppm_is_read_and_invalid_headers_are_refused() {
        let bytes = ppm(3, 2, |x, y| [x as u8, y as u8, 7]);
        let (w, h, rgb) = parse_ppm(&bytes).unwrap();
        assert_eq!((w, h, rgb.len(), &rgb[3..6]), (3, 2, 18, &[1, 0, 7][..]));
        let mut short = ppm(3, 2, |_, _| [0; 3]);
        short.pop();
        assert!(parse_ppm(&short).is_err());
        assert!(parse_ppm(b"P3\n1 1\n255\n0 0 0").is_err());
        assert!(parse_ppm(b"P6\n0 2\n255\n").is_err());
        assert!(parse_ppm(b"P6\n2 0\n255\n").is_err());
        assert!(parse_ppm(b"P61 1\n255\n\0\0\0").is_err());
        assert!(parse_ppm(b"P6\n1 1\n255x\0\0\0").is_err());
    }

    #[test]
    fn the_same_image_scores_one_and_a_black_one_scores_low_with_a_shift() {
        let read = |bytes: Vec<u8>| {
            let (w, h, rgb) = parse_ppm(&bytes).unwrap();
            frame(w, h, rgb)
        };
        let lit = read(ppm(64, 48, |x, y| {
            [(x * 4) as u8, (y * 5) as u8, ((x + y) * 2) as u8]
        }));
        let black = read(ppm(64, 48, |_, _| [0; 3]));
        let (s, shift) = compare(&lit, &lit).unwrap();
        assert!((s - 1.0).abs() < 1e-9 && shift == 0.0);
        let (s, shift) = compare(&lit, &black).unwrap();
        assert!(s < 0.5 && shift > 0.2, "ssim {s} shift {shift}");
        assert!(compare(&lit, &read(ppm(32, 48, |_, _| [0; 3]))).is_err());
        // A 4K frame is shrunk to 512 texels a side before the SSIM.
        assert_eq!(read(ppm(3840, 2160, |_, _| [9; 3])).shrunk, (480, 270));
    }

    #[test]
    fn names_pair_without_the_run_order_index_and_only_target_dumps_use_loose_keys() {
        assert_eq!(key("t3_60_1a2b000.ppm"), "60_1a2b000.ppm");
        assert_eq!(key("t12_60_1a2b000_f10.ppm"), "60_1a2b000_f10.ppm");
        assert_eq!(key("60_1a2b000.ppm"), "60_1a2b000.ppm");
        assert_eq!(key("t_60_1a2b000.ppm"), "t_60_1a2b000.ppm");
        assert_eq!(key("present_600.ppm"), "present_600.ppm");
        assert_eq!(key("other.ppm"), "other.ppm");
        let f = frame(4, 2, &[0; 24]);
        assert_eq!(
            loose_key("t1_60_1a2b000_alpha.ppm", &f).as_deref(),
            Some("60_alpha_4x2")
        );
        assert_eq!(
            loose_key("t1_60_1a2b000.ppm", &f).as_deref(),
            Some("60__4x2")
        );
        assert_eq!(loose_key("present_600.ppm", &f), None);
        assert_eq!(loose_key("present_1200.ppm", &f), None);
        assert_eq!(loose_key("other.ppm", &f), None);
    }

    #[test]
    fn dumps_keeps_colliding_prefixes_and_run_rejects_empty_candidate_or_mismatched_presents() {
        let dir_a = temp_dir("a");
        let dir_b = temp_dir("b");
        let dir_empty = temp_dir("empty");
        let img = ppm(4, 2, |_, _| [10, 20, 30]);
        std::fs::write(dir_a.join("t1_60_1a2b000.ppm"), &img).unwrap();
        std::fs::write(dir_a.join("t2_60_1a2b000.ppm"), &img).unwrap();
        let loaded = dumps(&dir_a).unwrap();
        assert_eq!(loaded.len(), 2);
        assert!(loaded.contains_key("t1_60_1a2b000.ppm"));
        assert!(loaded.contains_key("t2_60_1a2b000.ppm"));

        let limits = Limits {
            min_ssim: 0.8,
            max_shift: 0.1,
            allow_missing: true,
        };
        assert!(run(&dir_a, &dir_empty, &limits).is_err());

        // present_600.ppm and present_1200.ppm must never pair via loose_key.
        let dir_p1 = temp_dir("p1");
        let dir_p2 = temp_dir("p2");
        std::fs::write(dir_p1.join("present_600.ppm"), &img).unwrap();
        std::fs::write(dir_p2.join("present_1200.ppm"), &img).unwrap();
        let strict = Limits {
            min_ssim: 0.8,
            max_shift: 0.1,
            allow_missing: false,
        };
        assert_eq!(run(&dir_p1, &dir_p2, &strict).unwrap(), 2);

        for d in [dir_a, dir_b, dir_empty, dir_p1, dir_p2] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}
