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

/// High → interactive; normal → initiated; below-normal+ → utility/background.
pub fn qos_for_win_priority(priority: i32) -> QosClass {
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

pub fn qos_for_host_role(role: HostQosRole) -> QosClass {
    match role {
        HostQosRole::Interactive => QosClass::new(QOS_CLASS_USER_INTERACTIVE, 0),
        HostQosRole::Worker => QosClass::new(QOS_CLASS_USER_INITIATED, 0),
        HostQosRole::Utility => QosClass::new(QOS_CLASS_UTILITY, 0),
    }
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
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_BELOW_NORMAL),
            QosClass::new(QOS_CLASS_UTILITY, 0)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_LOWEST),
            QosClass::new(QOS_CLASS_UTILITY, -5)
        );
        assert_eq!(
            qos_for_win_priority(THREAD_PRIORITY_IDLE),
            QosClass::new(QOS_CLASS_BACKGROUND, 0)
        );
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
    }

    #[test]
    fn high_priority_is_not_left_at_default() {
        let qos = qos_for_win_priority(THREAD_PRIORITY_ABOVE_NORMAL);
        assert_ne!(qos.class, QOS_CLASS_DEFAULT);
        assert_eq!(qos.class, QOS_CLASS_USER_INTERACTIVE);
    }
}
