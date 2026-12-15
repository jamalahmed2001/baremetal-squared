//! The front end's switches: each switch this crate reads with `Switch::on` answers as
//! the expression the crate used before the registry (#513), for the values testers type.

use std::ffi::OsStr;

use baremetal_core::switches::Switch;

/// `env_on` / `env_flag` before the registry: a non-zero number is on, empty or zero is off,
/// unset or other text gives the default.
fn number(v: Option<&OsStr>, default: bool) -> bool {
    let Some(text) = v.and_then(OsStr::to_str).map(str::trim) else {
        return default;
    };
    if text.is_empty() {
        return false;
    }
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return default;
    }
    digits.bytes().any(|b| b != b'0')
}

#[test]
fn reads_keep_their_rule() {
    #[allow(clippy::type_complexity)]
    let old: &[(Switch, fn(Option<&OsStr>) -> bool)] = &[
        (baremetal_core::switches::LIST_DXIL, |v| v.is_some()),
        (baremetal_core::switches::NO_HANG_WATCHDOG, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::PREWARM_FIRST, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::STATS_HUD, |v| number(v, false)),
        (baremetal_core::switches::TRACE_PASSES_KEY, |v| {
            number(v, false)
        }),
    ];
    let values = [
        None,
        Some(""),
        Some("0"),
        Some("1"),
        Some("2"),
        Some("00"),
        Some(" 0"),
        Some("true"),
        Some("off"),
    ];
    for (switch, before) in old {
        for value in values {
            let raw = value.map(OsStr::new);
            assert_eq!(switch.on_for(raw), before(raw), "{}={value:?}", switch.name);
        }
    }
}
