//! Windows `SetThreadPriority` → macOS QoS (`VICTORY_THREAD_QOS=map|check`, default off).

use std::sync::OnceLock;

/// `QOS_CLASS_USER_INTERACTIVE` in `<sys/qos.h>`.
pub const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
/// `QOS_CLASS_USER_INITIATED` in `<sys/qos.h>`.
pub const QOS_CLASS_USER_INITIATED: u32 = 0x19;
/// `QOS_CLASS_DEFAULT` in `<sys/qos.h>`.
pub const QOS_CLASS_DEFAULT: u32 = 0x15;
/// `QOS_CLASS_UTILITY` in `<sys/qos.h>`.
pub const QOS_CLASS_UTILITY: u32 = 0x11;
/// `QOS_CLASS_BACKGROUND` in `<sys/qos.h>`.
pub const QOS_CLASS_BACKGROUND: u32 = 0x09;

/// Win32 `THREAD_PRIORITY_*` values the title passes to `SetThreadPriority`.
pub const THREAD_PRIORITY_IDLE: i32 = -15;
pub const THREAD_PRIORITY_LOWEST: i32 = -2;
pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
pub const THREAD_PRIORITY_NORMAL: i32 = 0;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
pub const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

/// Off-path demotion for shader-prewarm / put-off / pipeline-compile (perf cores, not E-only).
pub const COMPILE_POOL_QOS: QosClass = QosClass::new(QOS_CLASS_DEFAULT, -15);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadQosMode {
    Off,
    Map,
    Check,
}

impl ThreadQosMode {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("map") => Self::Map,
            Some(v) if v.eq_ignore_ascii_case("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub fn configured() -> Self {
        static MODE: OnceLock<ThreadQosMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(std::env::var("VICTORY_THREAD_QOS").ok().as_deref())
        })
    }

    pub fn applies(self) -> bool {
        matches!(self, Self::Map | Self::Check)
    }

    pub fn mutates(self) -> bool {
        matches!(self, Self::Map)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QosClass {
    pub class: u32,
    pub relative: i32,
}

impl QosClass {
    pub const fn new(class: u32, relative: i32) -> Self {
        Self { class, relative }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostQosRole {
    Interactive,
    Worker,
    Utility,
}

impl HostQosRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Worker => "worker",
            Self::Utility => "utility",
        }
    }
}

/// Raw Win32 → QoS before the TITLE/present floor.
pub fn qos_for_win_priority_raw(priority: i32) -> QosClass {
    match priority {
        THREAD_PRIORITY_TIME_CRITICAL | THREAD_PRIORITY_HIGHEST => {
            QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0)
        }
        THREAD_PRIORITY_ABOVE_NORMAL => QosClass::new(QOS_CLASS_USER_INTERACTIVE, -1),
        THREAD_PRIORITY_NORMAL => QosClass::new(QOS_CLASS_USER_INITIATED, 0),
        THREAD_PRIORITY_BELOW_NORMAL => QosClass::new(QOS_CLASS_UTILITY, 0),
        THREAD_PRIORITY_LOWEST => QosClass::new(QOS_CLASS_UTILITY, -5),
        THREAD_PRIORITY_IDLE => QosClass::new(QOS_CLASS_BACKGROUND, 0),
        p if p > THREAD_PRIORITY_HIGHEST => QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0),
        p if p < THREAD_PRIORITY_IDLE => QosClass::new(QOS_CLASS_BACKGROUND, 0),
        _ => QosClass::new(QOS_CLASS_USER_INITIATED, 0),
    }
}

/// Guest map with a floor at `USER_INITIATED` (TITLE / pool / present holders must not go lower).
pub fn qos_for_win_priority(priority: i32) -> QosClass {
    floor_at_user_initiated(qos_for_win_priority_raw(priority))
}

pub fn floor_at_user_initiated(qos: QosClass) -> QosClass {
    if qos.class < QOS_CLASS_USER_INITIATED {
        QosClass::new(QOS_CLASS_USER_INITIATED, 0)
    } else {
        qos
    }
}

pub fn qos_for_host_role(role: HostQosRole) -> QosClass {
    match role {
        HostQosRole::Interactive => QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0),
        HostQosRole::Worker => QosClass::new(QOS_CLASS_USER_INITIATED, 0),
        HostQosRole::Utility => QosClass::new(QOS_CLASS_UTILITY, 0),
    }
}

/// Higher class wins; same class keeps the less-negative relative priority.
pub fn max_qos(a: QosClass, b: QosClass) -> QosClass {
    match a.class.cmp(&b.class) {
        std::cmp::Ordering::Greater => a,
        std::cmp::Ordering::Less => b,
        std::cmp::Ordering::Equal => {
            if a.relative >= b.relative {
                a
            } else {
                b
            }
        }
    }
}

/// Guest priority after the floor, raised by any host role this thread already holds.
pub fn effective_guest_qos(priority: i32, host: Option<HostQosRole>) -> QosClass {
    let mut q = qos_for_win_priority(priority);
    if let Some(role) = host {
        q = max_qos(q, qos_for_host_role(role));
    }
    q
}

/// Fixed host-thread name → role. Compile/prewarm/put-off are omitted: they keep DEFAULT/−15.
pub fn host_role_for_thread_name(name: &str) -> Option<HostQosRole> {
    let n = name;
    if n.starts_with("victory native host")
        || n.starts_with("victory packet submit")
        || n.starts_with("victory native submit")
        || n.starts_with("victory parallel host")
        || n.starts_with("victory parallel encode")
        || n.starts_with("victory drawables")
        || n.starts_with("victory held work")
        || n.starts_with("victory-window")
    {
        return Some(HostQosRole::Interactive);
    }
    if n.starts_with("victory XMA decoder") || n.starts_with("xaudio2-callbacks") {
        return Some(HostQosRole::Worker);
    }
    if n.starts_with("dstorage")
        || n.starts_with("pipeline-archive")
        || n.starts_with("shader-cache-prune")
        || n.starts_with("victory texture scan")
        || n.starts_with("victory texture read")
        || n.starts_with("victory probe read")
        || n.starts_with("victory-upload")
        || n.starts_with("victory-caption")
        || n.starts_with("victory-release")
        || n.starts_with("victory timing probe")
        || n.starts_with("stop-on-signal")
    {
        return Some(HostQosRole::Utility);
    }
    None
}

pub fn format_host_plan(name: &str, role: HostQosRole) -> String {
    let qos = qos_for_host_role(role);
    format!(
        "victory: THREAD_QOS plan host name={name} role={} qos={:#x} rel={}",
        role.as_str(),
        qos.class,
        qos.relative
    )
}

pub fn format_win_plan(priority: i32) -> String {
    let qos = qos_for_win_priority(priority);
    format!(
        "victory: THREAD_QOS plan guest priority={priority} qos={:#x} rel={}",
        qos.class, qos.relative
    )
}

pub fn format_check_diff(kind: &str, on: QosClass, off_label: &str) -> String {
    format!(
        "victory: THREAD_QOS check {kind} on={:#x}/{} off={off_label} DIFF",
        on.class, on.relative
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_table_matches_the_design() {
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_TIME_CRITICAL),
            QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_HIGHEST),
            QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_ABOVE_NORMAL),
            QosClass::new(QOS_CLASS_USER_INTERACTIVE, -1)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_NORMAL),
            QosClass::new(QOS_CLASS_USER_INITIATED, 0)
        );
    }

    #[test]
    fn guest_floor_keeps_title_threads_at_least_user_initiated() {
        assert_eq!(
            qos_for_win_priority_raw(THREAD_PRIORITY_BELOW_NORMAL).class,
            QOS_CLASS_UTILITY
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_BELOW_NORMAL),
            QosClass::new(QOS_CLASS_USER_INITIATED, 0)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_LOWEST),
            QosClass::new(QOS_CLASS_USER_INITIATED, 0)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_IDLE),
            QosClass::new(QOS_CLASS_USER_INITIATED, 0)
        );
        assert_eq!(
            floor_at_user_initiated(QosClass::new(QOS_CLASS_BACKGROUND, 0)).class,
            QOS_CLASS_USER_INITIATED
        );
    }

    #[test]
    fn host_role_reapply_raises_guest_below_floor() {
        let demoted = effective_guest_qos(
            THREAD_PRIORITY_BELOW_NORMAL,
            Some(HostQosRole::Interactive),
        );
        assert_eq!(demoted.class, QOS_CLASS_USER_INTERACTIVE);
        let normal_on_present =
            effective_guest_qos(THREAD_PRIORITY_NORMAL, Some(HostQosRole::Interactive));
        assert_eq!(normal_on_present.class, QOS_CLASS_USER_INTERACTIVE);
        let worker = effective_guest_qos(THREAD_PRIORITY_IDLE, Some(HostQosRole::Worker));
        assert_eq!(worker.class, QOS_CLASS_USER_INITIATED);
    }

    #[test]
    fn compile_pool_stays_default_nice_not_utility() {
        assert_eq!(COMPILE_POOL_QOS.class, QOS_CLASS_DEFAULT);
        assert_eq!(COMPILE_POOL_QOS.relative, -15);
        assert_ne!(COMPILE_POOL_QOS.class, QOS_CLASS_UTILITY);
        assert_eq!(host_role_for_thread_name("shader-prewarm-1"), None);
        assert_eq!(host_role_for_thread_name("shader-put-off"), None);
        assert_eq!(host_role_for_thread_name("pipeline-compile-0"), None);
    }

    #[test]
    fn check_mode_does_not_mutate() {
        assert!(ThreadQosMode::Check.applies());
        assert!(!ThreadQosMode::Check.mutates());
        let on = qos_for_win_priority(THREAD_PRIORITY_HIGHEST);
        let line = format_check_diff("guest", on, "unchanged");
        assert!(line.contains("DIFF"));
        assert!(line.contains("off=unchanged"));
    }

    #[test]
    fn host_roles_match_the_design() {
        assert_eq!(
            qos_for_host_role(HostQosRole::Interactive).class,
            QOS_CLASS_USER_INTERACTIVE
        );
        assert_eq!(
            qos_for_host_role(HostQosRole::Worker).class,
            QOS_CLASS_USER_INITIATED
        );
        assert_eq!(
            qos_for_host_role(HostQosRole::Utility).class,
            QOS_CLASS_UTILITY
        );
    }

    #[test]
    fn mode_parses_map_check_and_off() {
        assert_eq!(ThreadQosMode::from_env_value(None), ThreadQosMode::Off);
        assert_eq!(ThreadQosMode::from_env_value(Some("0")), ThreadQosMode::Off);
        assert_eq!(ThreadQosMode::from_env_value(Some("off")), ThreadQosMode::Off);
        assert_eq!(ThreadQosMode::from_env_value(Some("map")), ThreadQosMode::Map);
        assert_eq!(ThreadQosMode::from_env_value(Some("MAP")), ThreadQosMode::Map);
        assert_eq!(ThreadQosMode::from_env_value(Some("check")), ThreadQosMode::Check);
        assert_eq!(ThreadQosMode::from_env_value(Some("1")), ThreadQosMode::Off);
        assert!(ThreadQosMode::Map.mutates());
    }

    #[test]
    fn high_priority_is_not_left_at_default() {
        let qos = qos_for_win_priority(THREAD_PRIORITY_ABOVE_NORMAL);
        assert_ne!(qos.class, QOS_CLASS_DEFAULT);
        assert_eq!(qos.class, QOS_CLASS_USER_INTERACTIVE);
    }

    #[test]
    fn host_name_table_puts_frame_threads_interactive() {
        for name in [
            "victory native host",
            "victory packet submit",
            "victory native submit",
            "victory parallel host",
            "victory parallel encode",
            "victory drawables",
            "victory held work",
            "victory-window",
        ] {
            assert_eq!(
                host_role_for_thread_name(name),
                Some(HostQosRole::Interactive),
                "{name}"
            );
        }
    }

    #[test]
    fn host_name_table_demotes_true_background_only() {
        for name in [
            "dstorage 0",
            "pipeline-archive",
            "victory texture scan",
            "victory-upload",
            "shader-cache-prune",
            "stop-on-signal",
        ] {
            assert_eq!(
                host_role_for_thread_name(name),
                Some(HostQosRole::Utility),
                "{name}"
            );
        }
        assert_eq!(
            host_role_for_thread_name("victory XMA decoder"),
            Some(HostQosRole::Worker)
        );
        assert_eq!(host_role_for_thread_name("title-thread"), None);
        assert_eq!(host_role_for_thread_name("title-main"), None);
    }

    #[test]
    fn check_plan_lines_name_role_and_qos() {
        let line = format_host_plan("victory packet submit", HostQosRole::Interactive);
        assert!(line.contains("role=interactive"));
        assert!(line.contains("qos=0x21"));
        let guest = format_win_plan(THREAD_PRIORITY_HIGHEST);
        assert!(guest.contains("priority=2"));
        assert!(guest.contains("qos=0x21"));
    }
}
