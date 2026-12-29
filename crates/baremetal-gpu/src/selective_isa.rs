//! `BAREMETAL_VIEW_INLINE` (default off): name fitting views whole in their descriptor
//! records instead of interning them in the `VIEWS` table (WinMac `WINMAC_VIEW_INLINE`).
//!
//! - unset / `off` / `0`: every view is a table entry (zero-cost: no inline attempt).
//! - `cbv`: fitting constant buffer views only.
//! - `all`: CBVs plus fitting placed SRV / UAV / typed-buffer views.
//!
//! When enabled, `view_inline_resolves` vs `view_locked_resolves` are logged once at exit.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Set when the switch is on: locked-path resolve counters are armed.
static COUNTS: AtomicBool = AtomicBool::new(false);

/// Whether resolve counters are live (`BAREMETAL_VIEW_INLINE` not off).
#[inline]
pub(crate) fn view_inline_counts() -> bool {
    COUNTS.load(Relaxed)
}

/// Which views a record may name whole instead of through the view table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewInline {
    Off,
    Cbv,
    All,
}

/// `BAREMETAL_VIEW_INLINE`'s rule.
pub(crate) fn view_inline_rule(value: Option<&str>) -> ViewInline {
    match value.map(str::trim) {
        Some("cbv") => ViewInline::Cbv,
        Some("all") => ViewInline::All,
        // Unknown values fail closed (table path).
        _ => ViewInline::Off,
    }
}

static EXIT_LOG_INSTALLED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn atexit(f: Option<unsafe extern "C" fn()>) -> i32;
}

extern "C" fn log_view_inline_counters() {
    let inline = super::view_inline_resolves();
    let locked = super::view_locked_resolves();
    tracing::info!(
        view_inline_resolves = inline,
        view_locked_resolves = locked,
        "BAREMETAL_VIEW_INLINE counters (once per run)"
    );
}

fn install_exit_log() {
    if EXIT_LOG_INSTALLED.swap(true, Relaxed) {
        return;
    }
    // SAFETY: callback only reads atomics and logs; registered once for process exit.
    unsafe {
        let _ = atexit(Some(log_view_inline_counters));
    }
}

/// `BAREMETAL_VIEW_INLINE`, read once.
pub(crate) fn view_inline() -> ViewInline {
    #[cfg(test)]
    if let Some(mode) = super::view_inline_forced() {
        COUNTS.store(!matches!(mode, ViewInline::Off), Relaxed);
        return mode;
    }
    static MODE: OnceLock<ViewInline> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = view_inline_rule(std::env::var("BAREMETAL_VIEW_INLINE").ok().as_deref());
        match mode {
            ViewInline::Off => {}
            ViewInline::Cbv => {
                COUNTS.store(true, Relaxed);
                tracing::info!(
                    "BAREMETAL_VIEW_INLINE=cbv: fitting constant buffer views are named whole in their records"
                );
                install_exit_log();
            }
            ViewInline::All => {
                COUNTS.store(true, Relaxed);
                tracing::info!(
                    "BAREMETAL_VIEW_INLINE=all: fitting CBVs and placed SRV/UAV/typed-buffer views are named whole in their records"
                );
                install_exit_log();
            }
        }
        mode
    })
}

#[cfg(test)]
mod viewinline_tests {
    use super::{ViewInline, view_inline_rule};

    #[test]
    fn viewinline_rule_defaults_off_and_accepts_cbv_all() {
        assert_eq!(view_inline_rule(None), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("0")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("off")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("yes")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("1")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("cbv")), ViewInline::Cbv);
        assert_eq!(view_inline_rule(Some(" all ")), ViewInline::All);
    }
}
