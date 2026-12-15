//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod cityhash;
pub mod pipelines;
pub mod sgd5;
pub mod shaderpack;

/// A specific build of the title's executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// RPF9 archive the title needs during startup, relative to its executable.
    pub startup_archive: &'static str,
    /// Read-only description of the build's title-screen engagement state.
    pub engagement_menu: Option<EngagementMenu>,
    /// Turns off the title's hang watchdog (`BAREMETAL_NO_HANG_WATCHDOG=1`):
    /// once a second it crashes the title on purpose if a registered
    /// thread's heartbeat is older than its limit, or the main thread has
    /// not finished a frame for 30 checks, which a world load streamed from
    /// slow storage and the first world frames outlast (#135).
    pub hang_watchdog: &'static [CodePatch],
}

#[derive(Debug, Clone, Copy)]
pub struct EngagementMenu {
    pub event_hub_rva: usize,
    pub event_id: u32,
    pub callback_rva: usize,
}

impl EngagementMenu {
    /// The account-picker callback is registered when the start screen becomes interactive.
    pub fn is_engaged(self, base: usize, mut read_pointer: impl FnMut(usize) -> Option<usize>) -> bool {
        let Some(hub) = base
            .checked_add(self.event_hub_rva)
            .and_then(&mut read_pointer)
            .filter(|address| *address != 0)
        else {
            return false;
        };
        let Some(callback) = base.checked_add(self.callback_rva) else {
            return false;
        };
        // The event map uses event ID modulo bucket count. Its nodes hold the
        // event ID, a listener list, and the next node in the same bucket.
        let Some(buckets) = hub.checked_add(0x20).and_then(&mut read_pointer) else {
            return false;
        };
        let count = hub.checked_add(0x28).and_then(&mut read_pointer).unwrap_or(0) as u32;
        if buckets == 0 || count == 0 {
            return false;
        }
        let offset = (self.event_id % count) as usize * size_of::<usize>();
        let mut node = buckets
            .checked_add(offset)
            .and_then(&mut read_pointer);
        // Bound both walks in case the title changes a list while it is being read.
        let mut listener = None;
        for _ in 0..256 {
            let Some(current) = node.filter(|address| *address != 0) else {
                break;
            };
            if read_pointer(current).map(|key| key as u32) == Some(self.event_id) {
                listener = current.checked_add(0x8).and_then(&mut read_pointer);
                break;
            }
            node = current
                .checked_add(0x28)
                .and_then(&mut read_pointer)
                .filter(|next| *next != current);
        }
        for _ in 0..256 {
            let Some(current) = listener.filter(|address| *address != 0) else {
                break;
            };
            if current
                .checked_add(0x8)
                .and_then(&mut read_pointer)
                == Some(callback)
            {
                return true;
            }
            listener = current
                .checked_add(0x10)
                .and_then(&mut read_pointer)
                .filter(|next| *next != current);
        }
        false
    }
}

/// Bytes to replace at an RVA of the mapped image, applied only where the
/// original bytes are found there.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub rva: u32,
    pub original: &'static [u8],
    pub replacement: &'static [u8],
}

/// Executables identified from a local package.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Series 1.0.2.1",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    startup_archive: "appdata0.rpf",
    engagement_menu: Some(EngagementMenu {
        event_hub_rva: 0x7f00518,
        event_id: 0xe,
        callback_rva: 0x2355ef0,
    }),
    // Each jump to the crash path made a two-byte NOP: after the heartbeat
    // comparison, and where each of the loop's two forms counts down its
    // 30 checks without a finished frame.
    hang_watchdog: &[
        CodePatch {
            rva: 0x2215bdc,
            original: &[0x73, 0x2e],
            replacement: &[0x66, 0x90],
        },
        CodePatch {
            rva: 0x2215c70,
            original: &[0x74, 0x04],
            replacement: &[0x66, 0x90],
        },
        CodePatch {
            rva: 0x2215d84,
            original: &[0x74, 0x04],
            replacement: &[0x66, 0x90],
        },
    ],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::EngagementMenu;

    #[test]
    fn engagement_requires_the_menu_state_to_be_registered() {
        let menu = EngagementMenu {
            event_hub_rva: 0x100,
            event_id: 0xe,
            callback_rva: 0x200,
        };
        let mut memory = std::collections::HashMap::from([
            (0x1100, 0x2000), // relocated image to hub
            (0x2020, 0x2800), // event bucket array
            (0x2028, 8),
            (0x2830, 0x3100), // bucket 6, shared by event 6 and event 14
            (0x3100, 0x6),
            (0x3128, 0x3200),
            (0x3200, 0xe),
            (0x3208, 0x4000), // start event points to a different listener
            (0x4008, 0x1300),
            (0x4010, 0x4000), // interrupted, cyclic list
            (0x5008, 0x1200), // menu callback exists but is not listening yet
        ]);
        assert!(!menu.is_engaged(0x1000, |address| memory.get(&address).copied()));
        memory.insert(0x4010, 0x5000);
        assert!(menu.is_engaged(0x1000, |address| memory.get(&address).copied()));
    }
}
