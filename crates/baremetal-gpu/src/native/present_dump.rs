//! `BAREMETAL_DUMP_PRESENTS=<dir>,<frame>[,...]` → `present_<frame>.ppm` from the presented
//! drawable after a host fence (#59). Title-plane readback is the black path; fail closed skips.

use super::glue::with_title;
use baremetal_backend::resources::Format;
use baremetal_metal::present::{present_dump_target, PresentDumpTarget};
use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Debug, PartialEq, Eq)]
struct Asked {
    dir: String,
    frames: BTreeSet<u64>,
}

fn parse(value: &str) -> Result<Asked, String> {
    let mut parts = value.split(',').map(str::trim);
    let dir = parts
        .next()
        .filter(|d| !d.is_empty())
        .ok_or("no folder")?
        .to_owned();
    let mut frames = BTreeSet::new();
    for p in parts.filter(|p| !p.is_empty()) {
        match p.parse::<u64>() {
            Ok(n) if n > 0 => frames.insert(n),
            _ => return Err(format!("`{p}` is not a frame number (1 or more)")),
        };
    }
    if frames.is_empty() {
        return Err("no frame number".into());
    }
    Ok(Asked { dir, frames })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let v = baremetal_core::switches::DUMP_PRESENTS.var().ok()?;
            parse(&v)
                .map_err(|e| tracing::warn!(value = v, "BAREMETAL_DUMP_PRESENTS ignored: {e}"))
                .ok()
        })
        .as_ref()
}

static SEEN: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

const GPU_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

fn skip(frame: u64, reason: &'static str) {
    let n = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(present = frame, skipped = n, reason, "present dump skipped");
}

/// A present of title textures `keys` on title queue `queue` was handed to the title.
pub(crate) fn presented(queue: usize, keys: &[usize]) {
    let Some(asked) = asked() else { return };
    let frame = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if !asked.frames.contains(&frame) {
        return;
    }
    // Capture target is the presented drawable; TitlePlane is the known black path.
    debug_assert_eq!(present_dump_target(), PresentDumpTarget::Presented);
    let _ = keys;
    match with_title(|t| t.signal_internal(queue, frame)) {
        Some(Ok(())) => {}
        Some(Err(e)) => {
            tracing::warn!(
                present = frame,
                %e,
                "presented frame not dumped (failed to queue GPU signal)"
            );
            skip(frame, "signal_failed");
            return;
        }
        None => {
            skip(frame, "no_title");
            return;
        }
    }
    let start = std::time::Instant::now();
    let finished = loop {
        let reached = with_title(|t| t.poll_internal());
        match reached {
            Some(v) if v >= frame => break true,
            None => break false,
            Some(_) if start.elapsed() >= GPU_WAIT => break false,
            Some(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    };
    let waited_ms = start.elapsed().as_millis() as u64;
    if !finished {
        skip(frame, "gpu_not_finished");
        return;
    }
    let Some((w, h, bgra)) = with_title(|t| t.surface().and_then(|s| s.read_last())).flatten()
    else {
        skip(frame, "no_presented_drawable");
        return;
    };
    let px = ppm(w, h, Format::Bgra8Unorm, &bgra);
    let name = format!("present_{frame}.ppm");
    if write(&asked.dir, &name, &px) {
        tracing::info!(
            present = frame,
            file = name,
            w,
            h,
            format = ?Format::Bgra8Unorm,
            finished,
            waited_ms,
            "presented frame dumped"
        );
    } else {
        skip(frame, "write_failed");
    }
}

fn ppm(w: usize, h: usize, format: Format, raw: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.reserve(w * h * 3);
    for p in raw.as_chunks::<4>().0.iter().take(w * h) {
        out.extend(match format {
            Format::Rgb10a2Unorm => {
                let v = u32::from_le_bytes(*p);
                [(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8]
            }
            Format::Bgra8Unorm | Format::Bgra8UnormSrgb => [p[2], p[1], p[0]],
            _ => [p[0], p[1], p[2]],
        });
    }
    out
}

fn write(dir: &str, name: &str, bytes: &[u8]) -> bool {
    static WARNED: AtomicBool = AtomicBool::new(false);
    let dir = std::path::Path::new(dir);
    let result = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join(name), bytes));
    if let Err(e) = &result
        && !WARNED.swap(true, Ordering::Relaxed)
    {
        tracing::warn!(
            error = %e,
            "presented frame {} not written (later failures are not logged)",
            dir.join(name).display()
        );
    }
    result.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_value_names_a_folder_and_frames() {
        let a = parse("/tmp/x, 300,120,,120").unwrap();
        assert_eq!(a.dir, "/tmp/x");
        assert_eq!(a.frames.into_iter().collect::<Vec<_>>(), [120, 300]);
    }

    #[test]
    fn a_value_without_a_folder_or_frame_or_with_a_typo_is_refused() {
        assert!(parse("").is_err());
        assert!(parse(",5").is_err());
        assert!(parse("/tmp/x").is_err());
        assert!(parse("/tmp/x,").is_err());
        assert!(parse("/tmp/x,0").is_err());
        assert!(parse("/tmp/x,12;13").is_err());
        assert!(parse("/tmp/x,12s").is_err());
    }

    #[test]
    fn texels_become_rgb_in_each_read_back_format() {
        let head = b"P6\n1 1\n255\n".len();
        assert_eq!(
            &ppm(1, 1, Format::Rgba8Unorm, &[1, 2, 3, 4])[head..],
            [1, 2, 3]
        );
        assert_eq!(
            &ppm(1, 1, Format::Bgra8Unorm, &[1, 2, 3, 4])[head..],
            [3, 2, 1]
        );
        let v: u32 = 0x3ff | (0x200 << 10) | (0x004 << 20);
        assert_eq!(
            &ppm(1, 1, Format::Rgb10a2Unorm, &v.to_le_bytes())[head..],
            [0xff, 0x80, 0x01]
        );
    }

    #[test]
    fn present_dump_wiring_uses_presented_drawable() {
        assert_eq!(present_dump_target(), PresentDumpTarget::Presented);
    }
}
