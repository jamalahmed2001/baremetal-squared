//! TITLE unlock hook for async-encode drain waits (`BAREMETAL_OFFLOCK_PREP`).

use std::sync::OnceLock;

static TITLE_UNLOCK: OnceLock<fn(&dyn Fn())> = OnceLock::new();

pub fn install_title_unlock(hook: fn(&dyn Fn())) {
    let _ = TITLE_UNLOCK.set(hook);
}

pub(crate) fn with_title_unlocked(f: impl FnOnce()) {
    if let Some(hook) = TITLE_UNLOCK.get() {
        let cell = std::cell::RefCell::new(Some(f));
        hook(&|| {
            if let Some(f) = cell.borrow_mut().take() {
                f();
            }
        });
    } else {
        f();
    }
}
