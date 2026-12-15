//! The loader's switches: each switch this crate reads with `Switch::on` answers as
//! the expression the crate used before the registry (#513), for the values testers type.

use std::ffi::OsStr;

use baremetal_core::switches::Switch;

#[test]
fn reads_keep_their_rule() {
    #[allow(clippy::type_complexity)]
    let old: &[(Switch, fn(Option<&OsStr>) -> bool)] = &[
        (baremetal_core::switches::EXIT_CHILD, |v| v.is_some()),
        (baremetal_core::switches::FAULT_STACK, |v| {
            v.is_some_and(|v| v != "0")
        }),
        (baremetal_core::switches::TRACE_IMPORTS, |v| {
            v.is_some_and(|v| v != "0")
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
