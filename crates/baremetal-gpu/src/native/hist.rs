//! `BAREMETAL_HIST=1`: per-shader draw/dispatch histogram (s339).

use baremetal_backend::resources::Format;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::quality_cuts::AttachShape;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Draw,
    Compute,
}

#[derive(Clone, Debug)]
struct Row {
    kind: Kind,
    count: u64,
    /// Sum of declared descriptor-table entries (mirror/prep cost proxy).
    cost: u64,
    root_table: u32,
    rt: String,
}

static ON: AtomicBool = AtomicBool::new(false);
static FRAME_TARGET: AtomicU64 = AtomicU64::new(3000);
static LAST_PRINTED: AtomicU64 = AtomicU64::new(0);
static ACCUM: Mutex<Option<(u64, HashMap<String, Row>)>> = Mutex::new(None);

pub(super) fn init_from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let on = matches!(
            baremetal_core::switches::HIST.var().ok().as_deref().map(str::trim),
            Some("1") | Some("on") | Some("true")
        );
        ON.store(on, Ordering::Relaxed);
        if !on {
            return;
        }
        let frame = baremetal_core::switches::HIST_FRAME
            .var()
            .ok()
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .and_then(|v| v.parse().ok())
            .filter(|&n: &u64| n > 0)
            .unwrap_or(3000);
        FRAME_TARGET.store(frame, Ordering::Relaxed);
    });
}

pub(super) fn enabled() -> bool {
    init_from_env();
    ON.load(Ordering::Relaxed)
}

fn rt_label(attach: Option<AttachShape>) -> String {
    let Some(a) = attach else {
        return "-".into();
    };
    match (a.color_count, a.depth) {
        (0, Some((fmt, w, h))) => format!("depth-only {fmt:?} {w}x{h}"),
        (n, Some((fmt, w, h))) if n > 0 => format!("color×{n}+{fmt:?} {w}x{h}"),
        (n, None) if n > 0 => format!("color×{n}"),
        _ => "no-rt".into(),
    }
}

fn is_hist_frame(frame: u64) -> bool {
    let target = FRAME_TARGET.load(Ordering::Relaxed);
    frame == target || (frame > target && frame.saturating_sub(target) % 1000 == 0)
}

fn flush_if_stale(guard: &mut Option<(u64, HashMap<String, Row>)>, frame: u64) {
    let Some((f, map)) = guard.as_mut() else {
        return;
    };
    if *f == frame {
        return;
    }
    if !map.is_empty() && LAST_PRINTED.load(Ordering::Relaxed) != *f {
        print_table(*f, map);
        LAST_PRINTED.store(*f, Ordering::Relaxed);
    }
    *guard = None;
}

/// One draw or dispatch toward this frame's histogram (call before quality cuts).
pub(super) fn note(
    frame: u64,
    hash: &str,
    kind: Kind,
    root_table: u32,
    cost: u64,
    attach: Option<AttachShape>,
) {
    if !enabled() {
        return;
    }
    let mut guard = ACCUM.lock().unwrap_or_else(|e| e.into_inner());
    flush_if_stale(&mut guard, frame);
    if !is_hist_frame(frame) || hash.is_empty() {
        return;
    }
    let slot = guard.get_or_insert_with(|| (frame, HashMap::new()));
    if slot.0 != frame {
        *slot = (frame, HashMap::new());
    }
    let row = slot.1.entry(hash.to_ascii_lowercase()).or_insert_with(|| Row {
        kind,
        count: 0,
        cost: 0,
        root_table,
        rt: rt_label(attach),
    });
    row.count = row.count.saturating_add(1);
    row.cost = row.cost.saturating_add(cost.max(1));
    if row.root_table == 0 {
        row.root_table = root_table;
    }
    if row.rt == "-" {
        row.rt = rt_label(attach);
    }
}

fn print_table(frame: u64, map: &HashMap<String, Row>) {
    let mut by_count: Vec<_> = map.iter().collect();
    by_count.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(b.0)));
    let mut by_cost: Vec<_> = map.iter().collect();
    by_cost.sort_by(|a, b| b.1.cost.cmp(&a.1.cost).then_with(|| a.0.cmp(b.0)));

    let mut lines = Vec::with_capacity(90);
    lines.push(format!(
        "BAREMETAL_HIST frame={frame} shaders={} (top 40 by count, then by cost=count×table_entries)",
        map.len()
    ));
    lines.push(
        "rank  count   cost  root  kind     hash              rt".into(),
    );
    for (i, (hash, row)) in by_count.iter().take(40).enumerate() {
        lines.push(format!(
            "{:>4} {:>6} {:>6} {:>5} {:<8} {:<16} {}",
            i + 1,
            row.count,
            row.cost,
            row.root_table,
            match row.kind {
                Kind::Draw => "draw",
                Kind::Compute => "compute",
            },
            hash,
            row.rt
        ));
    }
    lines.push("--- by estimated host cost share ---".into());
    for (i, (hash, row)) in by_cost.iter().take(40).enumerate() {
        lines.push(format!(
            "{:>4} {:>6} {:>6} {:>5} {:<8} {:<16} {}",
            i + 1,
            row.count,
            row.cost,
            row.root_table,
            match row.kind {
                Kind::Draw => "draw",
                Kind::Compute => "compute",
            },
            hash,
            row.rt
        ));
    }
    let body = lines.join("\n");
    tracing::warn!(target: "baremetal_hist", "{body}");
}

/// Primary 16-hex shader hash from a pipeline binding name (`"compute abcd..."` / multi-stage).
pub(super) fn primary_hash(name: &str) -> String {
    let mut last = String::new();
    for tok in name.split(|c: char| !c.is_ascii_hexdigit()) {
        if tok.len() == 16 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            last = tok.to_ascii_lowercase();
        }
    }
    last
}

pub(super) fn root_table_size(binding: Option<&super::list::Binding>) -> (u32, u64) {
    let Some(b) = binding else {
        return (0, 0);
    };
    let mut slots = 0u32;
    let mut entries = 0u64;
    for &(_, n) in &b.table_entries {
        slots = slots.saturating_add(1);
        entries = entries.saturating_add(n as u64);
    }
    if let Some(ps) = b.ps.as_ref() {
        for &(_, n) in &ps.table_entries {
            slots = slots.saturating_add(1);
            entries = entries.saturating_add(n as u64);
        }
    }
    (slots, entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_hash_takes_last_16_hex_token() {
        assert_eq!(
            primary_hash("compute 546300fd7f197dfe"),
            "546300fd7f197dfe"
        );
        assert_eq!(
            primary_hash("vertex aabbccddeeff0011 pixel 546300fd7f197dfe"),
            "546300fd7f197dfe"
        );
        assert_eq!(primary_hash("nohash"), "");
    }

    #[test]
    fn rt_label_marks_shadow_and_gbuffer() {
        assert_eq!(
            rt_label(Some(AttachShape {
                color_count: 0,
                depth: Some((Format::D16Unorm, 768, 768)),
            })),
            "depth-only D16Unorm 768x768"
        );
        assert!(rt_label(Some(AttachShape {
            color_count: 4,
            depth: Some((Format::D32FloatS8, 1280, 720)),
        }))
        .contains("color×4"));
    }
}
