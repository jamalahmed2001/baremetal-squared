//! `VICTORY_NATIVE_LOCK_SPLIT=1` (BareMetalVI #457): a list's recording keeps its calls as plain
//! [`Op`]s under the list's own mutex, and `TITLE`'s holder makes them at `ExecuteCommandLists`
//! ([`replay`]). Off by default.

use super::super::title::Op;
use super::*;

/// Whether recordings begun now are split (read once).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if FORCE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_NATIVE_LOCK_SPLIT");
        if on {
            tracing::info!("VICTORY_NATIVE_LOCK_SPLIT=1: lists record without the title lock");
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    pub(super) static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static SEEN: AtomicBool = AtomicBool::new(false);

fn seen() -> bool {
    SEEN.load(Ordering::Acquire)
}

thread_local! {
    static REPLAY: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

pub(super) fn replaying() -> Option<(usize, *mut MetalList, *mut MetalTitle)> {
    let (this, list, title) = REPLAY.with(std::cell::Cell::get);
    (title != 0).then_some((this, list as *mut MetalList, title as *mut MetalTitle))
}

/// Records `op` on `this` instead of running it now, when the list's recording is split.
pub(super) fn deferred(this: This, op: impl Fn(This) + 'static) -> bool {
    if !on() || this.is_null() || FAILED.load(Ordering::Acquire) || replaying().is_some() {
        return false;
    }
    let mut list = crate::list::native(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let split = match list.split {
        Some(split) => split,
        None => {
            let split = list.is_pristine();
            list.split = Some(split);
            if split {
                SEEN.store(true, Ordering::Release);
            }
            split
        }
    };
    if split {
        list.ops.push(Op(Arc::new(op)));
    }
    split
}

/// `Reset` of a split recording that holds ops only.
pub(super) fn reset(this: This) -> bool {
    if !seen() || this.is_null() || replaying().is_some() {
        return false;
    }
    let mut list = crate::list::native(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if list.split == Some(true) && list.is_pristine() {
        list.ops.clear();
        list.split = None;
        return true;
    }
    false
}

pub(super) fn split_ops(this: This) -> Option<Vec<Op>> {
    let list = crate::list::native(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    (list.split == Some(true)).then(|| list.ops.clone())
}

pub(super) fn any(lists: &[This]) -> bool {
    seen()
        && lists.iter().any(|&l| {
            !l.is_null()
                && crate::list::native(l)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .split
                    == Some(true)
        })
}

pub(super) fn all_ops(lists: &[This]) -> Option<Vec<(usize, Vec<Op>)>> {
    if !seen() {
        return None;
    }
    let live: Vec<This> = lists.iter().copied().filter(|l| !l.is_null()).collect();
    if live.is_empty() {
        return None;
    }
    live.iter()
        .map(|&l| split_ops(l).map(|ops| (l as usize, ops)))
        .collect()
}

pub(super) fn replay(t: &mut MetalTitle, this: This, ops: &[Op]) -> host_thread::Segments {
    let mut list = MetalList::default();
    struct Restore((usize, usize, usize));
    impl Drop for Restore {
        fn drop(&mut self) {
            REPLAY.with(|r| r.set(self.0));
        }
    }
    {
        let previous = REPLAY.with(|r| {
            r.replace((
                this as usize,
                &mut list as *mut MetalList as usize,
                t as *mut MetalTitle as usize,
            ))
        });
        let _restore = Restore(previous);
        for op in ops {
            (op.0)(this);
        }
    }
    let segments = list.segments(t);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            ops = ops.len(),
            segments = segments.len(),
            "VICTORY_NATIVE_LOCK_SPLIT: first replay"
        )
    });
    segments
}

pub(super) fn lists_segments(t: &mut MetalTitle, lists: &[This]) -> host_thread::Segments {
    let mut segments = Vec::new();
    for &l in lists.iter().filter(|l| !l.is_null()) {
        match seen().then(|| split_ops(l)).flatten() {
            Some(ops) => segments.extend(replay(t, l, &ops)),
            None => {
                let mut list = crate::list::native(l)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                resolve_pending_roots(t, &mut list);
                segments.extend(list.segments(t));
            }
        }
    }
    segments
}

pub(super) fn replay_all(t: &mut MetalTitle, ops: &[(usize, Vec<Op>)]) -> host_thread::Segments {
    let mut segments = Vec::new();
    for (l, ops) in ops {
        segments.extend(replay(t, *l as This, ops));
    }
    segments
}
