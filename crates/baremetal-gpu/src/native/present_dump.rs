//! `BAREMETAL_DUMP_PRESENTS=<dir>,<frame>[,<frame>...]`: the picture each listed present shows,
//! saved as `<dir>/present_<frame>.ppm` (#59). Frames count presents from 1, as the `present=`
//! field of the `frame targets` and `targets dumped of this frame` log lines does, so a dump can
//! be asked for by frame number instead of by seconds (`BAREMETAL_DUMP_TARGETS`).
//!
//! The dump runs on the submit thread after that present's work went to the GPU: an internal
//! host-only fence signal queued behind it on the presenting queue says when the GPU has finished,
//! and only then is the captured host texture read, so the image is the finished frame. The wait
//! holds back only the listed frames. Only the first plane of a present is saved (the title's own
//! picture, not an overlay plane).
//!
//! Off, it costs one read of a value made once per run; the switch is read once.

use super::glue::with_title;
use baremetal_backend::resources::{Format, ResourceBackend};
use baremetal_metal::gfx::Texture;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The folder and the frames of `BAREMETAL_DUMP_PRESENTS`.
#[derive(Debug, PartialEq, Eq)]
struct Asked {
    dir: String,
    frames: BTreeSet<u64>,
}

/// `<dir>,<frame>[,<frame>...]`; an error, with the reason, for no folder or no frame. A part that
/// is not a frame number (1 or more) makes the whole value invalid: a typo must not silently
/// dump nothing.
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

/// The switch, read once.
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

/// Presents seen so far (only counted while the switch is on): the frame number of the present
/// being run. One `Job::Present` runs per title present, in order, so this follows `PRESENTS`.
static SEEN: AtomicU64 = AtomicU64::new(0);

/// How long a dump waits for the GPU to finish its frame before it reads what is there.
const GPU_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// 8-bit RGBA/BGRA and R10G10B10A2: four bytes a texel, read back straight into RGB.
fn supported_format(format: Format) -> bool {
    matches!(
        format,
        Format::Rgb10a2Unorm
            | Format::Rgba8Unorm
            | Format::Rgba8UnormSrgb
            | Format::Bgra8Unorm
            | Format::Bgra8UnormSrgb
    )
}

enum Prepared {
    Dump {
        w: usize,
        h: usize,
        format: Format,
        tex: Rc<Texture>,
    },
    NotFound,
    UnsupportedFormat {
        w: usize,
        h: usize,
        format: Format,
    },
    SizeMismatch {
        w: usize,
        h: usize,
        host_w: usize,
        host_h: usize,
        format: Format,
    },
    SignalFailed(String),
}

/// A present of title textures `keys` on title queue `queue` was handed to the title
/// (`glue::present_now`). Dumps it if its frame is listed.
pub(crate) fn presented(queue: usize, keys: &[usize]) {
    let Some(asked) = asked() else { return };
    let frame = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if !asked.frames.contains(&frame) {
        return;
    }
    let Some(&key) = keys.first() else { return };
    // Capture texture metadata and clone the host `Rc<Texture>` under TITLE before releasing the
    // lock to wait: `key` is never dereferenced after waiting.
    let Some(prepared) = with_title(|t| {
        let Some(tex) = t.texture_of(key) else {
            return Prepared::NotFound;
        };
        let Some(desc) = t.title_desc(key) else {
            return Prepared::NotFound;
        };
        let (w, h) = (desc.width, desc.height);
        let format = tex.format();
        if !supported_format(desc.format) || !supported_format(format) {
            return Prepared::UnsupportedFormat {
                w,
                h,
                format: desc.format,
            };
        }
        let (host_w, host_h) = tex.dimensions();
        if w == 0
            || h == 0
            || (host_w, host_h) != (w, h)
            || w.checked_mul(h).and_then(|n| n.checked_mul(4)).is_none()
        {
            return Prepared::SizeMismatch {
                w,
                h,
                host_w,
                host_h,
                format,
            };
        }
        if let Err(e) = t.signal_internal(queue, frame) {
            return Prepared::SignalFailed(e);
        }
        Prepared::Dump { w, h, format, tex }
    }) else {
        return;
    };
    let (w, h, format, tex) = match prepared {
        Prepared::Dump { w, h, format, tex } => (w, h, format, tex),
        Prepared::NotFound => {
            tracing::info!(
                present = frame,
                key = format!("{key:#x}"),
                "presented frame not dumped (texture not found)"
            );
            return;
        }
        Prepared::UnsupportedFormat { w, h, format } => {
            tracing::info!(
                present = frame,
                w,
                h,
                format = ?format,
                "presented frame not dumped (unsupported format)"
            );
            return;
        }
        Prepared::SizeMismatch {
            w,
            h,
            host_w,
            host_h,
            format,
        } => {
            tracing::info!(
                present = frame,
                w,
                h,
                host_w,
                host_h,
                format = ?format,
                "presented frame not dumped (host texture size mismatch)"
            );
            return;
        }
        Prepared::SignalFailed(error) => {
            tracing::warn!(
                present = frame,
                %error,
                "presented frame not dumped (failed to queue GPU signal)"
            );
            return;
        }
    };
    let start = std::time::Instant::now();
    let finished = loop {
        // The lock is let go between polls: other threads keep the held queues moving.
        let reached = with_title(|t| t.poll_internal());
        match reached {
            Some(v) if v >= frame => break true,
            None => break false,
            Some(_) if start.elapsed() >= GPU_WAIT => break false,
            Some(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    };
    let waited_ms = start.elapsed().as_millis() as u64;
    let Some(raw) = with_title(|t| {
        let mut raw = vec![0u8; w * h * 4];
        t.host
            .backend
            .read_texture(&tex, 0, 0, &mut raw, w * 4, w * h * 4);
        // Drop `Rc<Texture>` under `TITLE`, matching every other clone/drop of host `Rc`s.
        drop(tex);
        raw
    }) else {
        return;
    };
    let px = ppm(w, h, format, &raw);
    let name = format!("present_{frame}.ppm");
    if write(&asked.dir, &name, &px) {
        tracing::info!(
            present = frame,
            file = name,
            w,
            h,
            format = ?format,
            finished,
            waited_ms,
            "presented frame dumped"
        );
    }
}

/// `raw` (`w` by `h` texels of four bytes in `format`) as a P6 PPM, alpha dropped. The 10-bit
/// channels keep their top 8 bits: the picture as it is encoded, not tone-mapped.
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

/// Writes `bytes` to `dir/name`, making the folder first. The first failure is logged, later
/// ones are not.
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
        // R10G10B10A2: r = 0x3ff, g = 0x200, b = 0x004.
        let v: u32 = 0x3ff | (0x200 << 10) | (0x004 << 20);
        assert_eq!(
            &ppm(1, 1, Format::Rgb10a2Unorm, &v.to_le_bytes())[head..],
            [0xff, 0x80, 0x01]
        );
    }
}
