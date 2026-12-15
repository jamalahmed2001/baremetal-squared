//! The system calls' switches: each switch this crate reads with `Switch::on` answers as
//! the expression the crate used before the registry (#513), for the values testers type.

use std::ffi::OsStr;

use baremetal_core::switches::Switch;

#[test]
fn reads_keep_their_rule() {
    #[allow(clippy::type_complexity)]
    let old: &[(Switch, fn(Option<&OsStr>) -> bool)] = &[
        (baremetal_core::switches::DSTORAGE_LOG, |v| v.is_some()),
        (baremetal_core::switches::GUESS_DSP, |v| v.is_some()),
        (baremetal_core::switches::REPORT_HDR, |v| {
            v.is_some_and(|v| v == "1")
        }),
        (baremetal_core::switches::TRACE_DSP, |v| v.is_some()),
        (baremetal_core::switches::TRACE_DSTORAGE_FILES, |v| {
            v.is_some()
        }),
        (baremetal_core::switches::TRACE_FILES, |v| v.is_some()),
        (baremetal_core::switches::TRACE_HANDLES, |v| v.is_some()),
        (baremetal_core::switches::TRACE_OWNERS, |v| v.is_some()),
        (baremetal_core::switches::TRACE_RESUME, |v| v.is_some()),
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
