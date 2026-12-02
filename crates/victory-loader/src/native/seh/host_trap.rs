//! `VICTORY_TRACE_HOST_TRAP=1`: name host traps and panics (off by default).

use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

static INSTALLED_PANIC: AtomicBool = AtomicBool::new(false);

pub(crate) fn parse_enabled(v: Option<&str>) -> bool {
    v.is_some_and(|s| s.trim() == "1")
}

/// Whether `VICTORY_TRACE_HOST_TRAP=1`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_TRACE_HOST_TRAP").ok().as_deref()))
}

/// One-line panic text for tests and the panic hook.
pub fn format_panic_line(loc: &str, msg: &str, tid: u64, thread_name: &str) -> String {
    format!("host-trap panic loc={loc} msg={msg} tid={tid} thread-name={thread_name}")
}

fn current_tid() -> u64 {
    #[cfg(any(windows, target_os = "macos"))]
    {
        victory_platform::thread::current_id() as u64
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        0
    }
}

/// Install a panic hook that prints `host-trap panic …` then chains the previous hook.
pub fn install_panic_hook() {
    if !enabled() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let loc = info
                .location()
                .map(|l| format!("{}:{}", l.file(), l.line()))
                .unwrap_or_else(|| "?".into());
            let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.clone()
            } else {
                "?".into()
            };
            let thread = std::thread::current();
            let name = thread.name().unwrap_or("?");
            let line = format_panic_line(&loc, &msg, current_tid(), name);
            eprintln!("VIctory: {line}");
            let _ = std::io::Write::flush(&mut std::io::stderr());
            prev(info);
        }));
        INSTALLED_PANIC.store(true, Ordering::Release);
    });
}

/// Whether [`install_panic_hook`] has installed (for tests).
pub fn panic_hook_installed() -> bool {
    INSTALLED_PANIC.load(Ordering::Acquire)
}

/// Metal command-buffer fatal latch note (ordinary threads).
pub fn note_metal_cb_fail(code: i64, desc: &str) {
    if !enabled() {
        return;
    }
    let thread = std::thread::current();
    let name = thread.name().unwrap_or("?");
    let desc: String = desc.chars().take(120).collect();
    eprintln!(
        "VIctory: host-trap metal-cb-fail code={code} desc={desc} tid={} thread-name={name}",
        current_tid()
    );
    let _ = std::io::Write::flush(&mut std::io::stderr());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_panic_line_shape() {
        let line = format_panic_line("a.rs:9", "boom", 7, "t");
        assert!(line.contains("host-trap panic"), "{line}");
        assert!(line.contains("loc=a.rs:9"), "{line}");
        assert!(line.contains("msg=boom"), "{line}");
        assert!(line.contains("tid=7"), "{line}");
        assert!(line.contains("thread-name=t"), "{line}");
    }

    #[test]
    fn parse_enabled_gate() {
        assert!(parse_enabled(Some("1")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(None));
    }

    #[test]
    fn install_panic_hook_off_is_noop() {
        // Without the env switch the Once never runs; flag stays false.
        if !enabled() {
            install_panic_hook();
            assert!(!panic_hook_installed());
        }
    }
}
