//! `BAREMETAL_TRACE_THREAD_RACE`: create/start and pool writer/reader dumps (docs/thread-crash.md).

use std::sync::OnceLock;

/// Env name: set to anything but `0` to log create/start and pool pairs.
pub(crate) const ENV: &str = "BAREMETAL_TRACE_THREAD_RACE";

pub(crate) fn env_on(raw: Option<&std::ffi::OsStr>) -> bool {
    matches!(raw, Some(v) if v != "0")
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on(std::env::var_os(ENV).as_deref()))
}

pub(crate) fn create_thread_line(
    creator: u32,
    start: usize,
    param: usize,
    flags: u32,
    stack: usize,
) -> String {
    format!(
        "raceaudit create-thread creator={creator} start={start:#x} param={param:#x} flags={flags:#x} stack={stack:#x}"
    )
}

pub(crate) fn start_thread_line(tid: u32, start: usize, param: usize) -> String {
    format!("raceaudit start-thread tid={tid} start={start:#x} param={param:#x}")
}

pub(crate) fn pool_create_line(
    kind: &str,
    callback: usize,
    context: usize,
    object: usize,
) -> String {
    format!(
        "raceaudit pool-create kind={kind} callback={callback:#x} context={context:#x} object={object:#x}"
    )
}

pub(crate) fn pool_submit_line(object: usize, callback: usize, context: usize, ticket: u64) -> String {
    format!(
        "raceaudit pool-submit object={object:#x} callback={callback:#x} context={context:#x} ticket={ticket}"
    )
}

pub(crate) fn pool_invoke_line(object: usize, callback: usize, context: usize, instance: u64) -> String {
    format!(
        "raceaudit pool-invoke object={object:#x} callback={callback:#x} context={context:#x} instance={instance:#x}"
    )
}

/// CreateThread call site: creator tid + marshalled start/param/flags/stack.
pub(crate) fn log_create_thread(start: usize, param: usize, flags: u32, stack: usize) {
    if !on() {
        return;
    }
    tracing::warn!(
        "{}",
        create_thread_line(baremetal_platform::thread::current_id(), start, param, flags, stack)
    );
}

/// After the suspend gate: worker tid + the same by-value start/param the closure holds.
pub(crate) fn log_start_thread(start: usize, param: usize) {
    if !on() {
        return;
    }
    tracing::warn!(
        "{}",
        start_thread_line(baremetal_platform::thread::current_id(), start, param)
    );
}

pub(crate) fn log_pool_create(kind: &str, callback: usize, context: usize, object: usize) {
    if !on() {
        return;
    }
    tracing::warn!("{}", pool_create_line(kind, callback, context, object));
}

pub(crate) fn log_pool_submit(object: usize, callback: usize, context: usize, ticket: u64) {
    if !on() {
        return;
    }
    tracing::warn!("{}", pool_submit_line(object, callback, context, ticket));
}

pub(crate) fn log_pool_invoke(object: usize, callback: usize, context: usize, instance: u64) {
    if !on() {
        return;
    }
    tracing::warn!("{}", pool_invoke_line(object, callback, context, instance));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn raceaudit_thread_race_env_off_by_default() {
        assert!(!env_on(None));
        assert!(!env_on(Some(OsStr::new("0"))));
        assert!(env_on(Some(OsStr::new("1"))));
        assert!(env_on(Some(OsStr::new(""))));
    }

    #[test]
    fn raceaudit_create_and_start_lines_name_start_param() {
        let create = create_thread_line(42, 0x1422_15ea0, 0x1471_b99d0, 0x4, 0x57800);
        assert!(create.starts_with("raceaudit create-thread "), "{create}");
        assert!(create.contains("creator=42"), "{create}");
        assert!(create.contains("start=0x142215ea0"), "{create}");
        assert!(create.contains("param=0x1471b99d0"), "{create}");
        assert!(create.contains("flags=0x4"), "{create}");
        assert!(create.contains("stack=0x57800"), "{create}");

        let start = start_thread_line(99, 0x1422_15ea0, 0x1471_b99d0);
        assert!(start.starts_with("raceaudit start-thread "), "{start}");
        assert!(start.contains("tid=99"), "{start}");
        assert!(start.contains("start=0x142215ea0"), "{start}");
        assert!(start.contains("param=0x1471b99d0"), "{start}");
    }

    #[test]
    fn raceaudit_pool_writer_reader_lines_pair_callback_context() {
        let create = pool_create_line("work", 0x10b5_b7e10, 0x70c1_523940, 0x1000);
        assert!(create.starts_with("raceaudit pool-create "), "{create}");
        assert!(create.contains("kind=work"), "{create}");
        assert!(create.contains("callback=0x10b5b7e10"), "{create}");
        assert!(create.contains("context=0x70c1523940"), "{create}");
        assert!(create.contains("object=0x1000"), "{create}");

        let submit = pool_submit_line(0x1000, 0x10b5_b7e10, 0x70c1_523940, 7);
        assert!(submit.starts_with("raceaudit pool-submit "), "{submit}");
        assert!(submit.contains("ticket=7"), "{submit}");
        assert!(submit.contains("context=0x70c1523940"), "{submit}");

        let invoke = pool_invoke_line(0x1000, 0x10b5_b7e10, 0, 0x2000);
        assert!(invoke.starts_with("raceaudit pool-invoke "), "{invoke}");
        assert!(invoke.contains("context=0x0"), "{invoke}");
        assert!(invoke.contains("instance=0x2000"), "{invoke}");
    }
}
