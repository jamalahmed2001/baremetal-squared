//! `BAREMETAL_TRACE_SILENT=1`: what the native host hands the GPU in place of what the title asked,
//! without dropping the command or saying so.
//!
//! Memory the GPU cannot reach reads as zeros: a translated shader's root view outside every pool
//! gets the null view pair, and an address it computes from a root view's dwords looks up a null
//! page of the page table. Neither drops the command, so no `dropped_*` counter sees it. That is
//! how a list's upload memory on the host heap went unseen while the ray-tracing structure
//! builder's update read zeros from it (#138). A descriptor table entry that fails to mirror at a
//! submission keeps its old view for that submission (`table-view`). This switch counts such
//! places by kind, shader (the pipeline's hashes), root parameter and the address's class, and
//! logs the most frequent once every two seconds, and once more at exit ([`flush`]):
//!
//! `silent: <kind> <program> slot=<n> class=<class> n=<count> uses=<all> first=<address>`
//!
//! `uses` counts every use of that kind, program and root parameter in the same two seconds,
//! silent or not, so `n/uses` is the share that read zeros. Classes: `host-heap` (above 2^40: the
//! host's heap, never title memory), `host-buffer` (the host owns a buffer there, outside the pool
//! table), `unmapped` (no pool maps it), `entry` (a table entry: `first` is its handle), `null`
//! (address 0). A title sets address 0 on purpose for a parameter its shader does not read, so
//! `null` keys are summed into one `silent: null` line, not ranked. Off, each site costs one
//! relaxed load.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const EVERY: Duration = Duration::from_secs(2);
const TOP: usize = 16;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_TRACE_SILENT"))
}

/// The class of a title address the GPU reads as zeros (`host_buffer`: the host owns a buffer there).
pub fn class(address: u64, host_buffer: bool) -> &'static str {
    if address == 0 {
        "null"
    } else if address >> 40 != 0 {
        "host-heap"
    } else if host_buffer {
        "host-buffer"
    } else {
        "unmapped"
    }
}

type Key = (&'static str, String, u32, &'static str);

#[derive(Default)]
struct Stats {
    /// Count and first address of each key since the last report.
    by: HashMap<Key, (u64, u64)>,
    /// Uses, silent or not, of each kind and root parameter, by program, since the last report.
    uses: HashMap<(&'static str, u32), HashMap<String, u64>>,
}

impl Stats {
    fn add(&mut self, key: Key, address: u64) {
        let e = self.by.entry(key).or_insert((0, address));
        e.0 += 1;
    }

    fn used(&mut self, kind: &'static str, program: &str, slot: u32) {
        let by = self.uses.entry((kind, slot)).or_default();
        match by.get_mut(program) {
            Some(n) => *n += 1,
            None => {
                by.insert(program.to_string(), 1);
            }
        }
    }

    /// The report lines, most frequent first, and empties the counts.
    fn take(&mut self) -> Vec<String> {
        let uses = std::mem::take(&mut self.uses);
        let (null, mut rows): (Vec<_>, Vec<_>) = self.by.drain().partition(|(k, _)| k.3 == "null");
        rows.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        let more = rows.len().saturating_sub(TOP);
        let mut lines: Vec<String> = rows
            .into_iter()
            .take(TOP)
            .map(|((kind, program, slot, class), (n, first))| {
                let all = uses.get(&(kind, slot)).and_then(|by| by.get(&program));
                let all = all.map(|u| format!(" uses={u}")).unwrap_or_default();
                format!("silent: {kind} {program} slot={slot} class={class} n={n}{all} first={first:#x}")
            })
            .collect();
        if more > 0 {
            lines.push(format!("silent: {more} more keys"));
        }
        if !null.is_empty() {
            let n: u64 = null.iter().map(|(_, (n, _))| n).sum();
            lines.push(format!("silent: null n={n} keys={} (address 0, often set on purpose)", null.len()));
        }
        lines
    }
}

static STATS: Mutex<Option<(Instant, Stats)>> = Mutex::new(None);

/// Runs `f` on the counts, and logs a report when one is due.
fn with(f: impl FnOnce(&mut Stats)) {
    let mut guard = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, stats) = guard.get_or_insert_with(|| (Instant::now(), Stats::default()));
    f(stats);
    if since.elapsed() >= EVERY {
        for line in stats.take() {
            tracing::warn!("{line}");
        }
        *since = Instant::now();
    }
}

/// Counts one substitution of `kind` for `program`'s root parameter `slot` at `address`.
pub fn note(kind: &'static str, program: &str, slot: u32, address: u64, class: &'static str) {
    with(|s| s.add((kind, program.to_string(), slot, class), address));
}

/// Counts one use of `kind` for `program`'s root parameter `slot`, silent or not (the `uses=`).
pub fn used(kind: &'static str, program: &str, slot: u32) {
    with(|s| s.used(kind, program, slot));
}

/// Logs what was counted since the last report: at exit, and from the fatal fault hook, so the
/// last two seconds are not lost. `try_lock`: a fault may come while a thread holds the counts.
pub fn flush() {
    if !on() {
        return;
    }
    let Ok(mut guard) = STATS.try_lock() else { return };
    if let Some((_, stats)) = guard.as_mut() {
        for line in stats.take() {
            tracing::warn!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_classed_and_counts_are_reported_most_frequent_first() {
        assert_eq!(class(0, false), "null");
        assert_eq!(class(0x7fa9_a78f_b960, false), "host-heap");
        assert_eq!(class(0xa70_1000, true), "host-buffer");
        assert_eq!(class(0xa70_1000, false), "unmapped");
        let mut s = Stats::default();
        for _ in 0..3 {
            s.add(("root-view", "compute 5062bc7a48e842f8".into(), 5, "host-heap"), 0x7fa9_0000_0000);
        }
        s.add(("root-address", "compute c42a31951201f9a0".into(), 0, "unmapped"), 0x1000);
        let lines = s.take();
        assert_eq!(
            lines[0],
            "silent: root-view compute 5062bc7a48e842f8 slot=5 class=host-heap n=3 first=0x7fa900000000"
        );
        assert!(lines[1].contains("root-address") && lines[1].contains("n=1"));
        assert!(s.take().is_empty(), "the counts start over after a report");
    }

    #[test]
    fn uses_give_the_silent_share_and_null_keys_are_summed_apart() {
        let mut s = Stats::default();
        s.add(("root-view", "compute aa".into(), 2, "unmapped"), 0x1000);
        for _ in 0..4 {
            s.used("root-view", "compute aa", 2);
        }
        s.used("root-view", "compute aa", 3);
        s.add(("root-address", "compute bb".into(), 1, "null"), 0);
        s.add(("root-address", "compute cc".into(), 1, "null"), 0);
        s.add(("root-address", "compute cc".into(), 1, "null"), 0);
        let lines = s.take();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0], "silent: root-view compute aa slot=2 class=unmapped n=1 uses=4 first=0x1000");
        assert_eq!(lines[1], "silent: null n=3 keys=2 (address 0, often set on purpose)");
        assert!(s.take().is_empty(), "uses start over too");
    }
}
