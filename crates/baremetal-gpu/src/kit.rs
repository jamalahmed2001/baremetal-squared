//! `BAREMETAL_TRACE_KIT=1`: what the title uses that the console kit defines and we do not handle
//! (yet), so a run says which of those gaps matter. Each distinct line is logged the first time and
//! again at 10, 100, 1000, ... sightings, with its count: "kit: <what> <detail> (seen N)".
//! Off by default; costs one load when off.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Whether `BAREMETAL_TRACE_KIT` is set.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_KIT").is_some())
}

/// Notes one sighting of `what` with `detail` (made only when the trace is on).
pub fn note(what: &'static str, detail: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let detail = detail();
    let n = count(what, &detail);
    if power_of_ten(n) {
        tracing::warn!("kit: {what} {detail} (seen {n})");
    }
}

fn power_of_ten(mut n: u64) -> bool {
    while n >= 10 && n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

/// Counts one sighting; the count so far.
fn count(what: &'static str, detail: &str) -> u64 {
    static SEEN: Mutex<Option<HashMap<(&'static str, String), u64>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let n = seen.get_or_insert_default().entry((what, detail.to_owned())).or_default();
    *n += 1;
    *n
}

#[cfg(test)]
mod tests {
    #[test]
    fn sightings_are_counted_per_line() {
        assert_eq!(super::count("test a", "x"), 1);
        assert_eq!(super::count("test a", "x"), 2);
        assert_eq!(super::count("test a", "y"), 1);
        assert_eq!(super::count("test b", "x"), 1);
        let logged: Vec<u64> = (1..=1000).filter(|&n| super::power_of_ten(n)).collect();
        assert_eq!(logged, [1, 10, 100, 1000]);
    }
}
