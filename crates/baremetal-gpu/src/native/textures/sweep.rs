use super::HEAP_READ_KEEP;

#[derive(Default)]
pub(in crate::native) struct SweepFrame {
    present_due: Option<bool>,
    trim_bucket: u64,
}

impl SweepFrame {
    pub(in crate::native) fn presented(&mut self) {
        self.present_due = Some(true);
    }

    pub(super) fn take(&mut self, once: bool) -> bool {
        !once || self.present_due.as_mut().is_none_or(std::mem::take)
    }

    pub(super) fn trim_due(&mut self, serial: u64, once: bool) -> bool {
        if once && self.present_due.is_some() {
            let bucket = serial / HEAP_READ_KEEP;
            std::mem::replace(&mut self.trim_bucket, bucket) != bucket
        } else {
            serial.is_multiple_of(HEAP_READ_KEEP)
        }
    }
}

pub(super) fn sweeps_per_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // Harvest gate: default OFF. Also honour the existing switch when unset.
        match std::env::var("BAREMETAL_TEXTURE_SWEEP_GATED") {
            Ok(v) => {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
            }
            Err(_) => baremetal_core::switches::TEXTURE_SWEEP_PER_FRAME.on(),
        }
    })
}

#[cfg(test)]
#[test]
fn periodic_texture_sweeps_follow_present_boundaries() {
    let mut sweep = SweepFrame::default();
    assert!(sweep.take(true));
    assert!(sweep.take(true));
    sweep.presented();
    assert!(sweep.take(true));
    assert!(!sweep.take(true));
    sweep.presented();
    assert!(sweep.take(true));
    assert!(!sweep.trim_due(4, true));
    assert!(sweep.trim_due(HEAP_READ_KEEP + 2, true));
    assert!(!sweep.trim_due(HEAP_READ_KEEP + 4, true));
    assert!(!sweep.take(true));
    assert!(sweep.take(false));
}

#[cfg(test)]
#[test]
fn texture_sweep_gated_defaults_off_without_env() {
    // sweeps_per_frame is OnceLock; without BAREMETAL_TEXTURE_SWEEP_GATED=1 it stays off
    // unless TEXTURE_SWEEP_PER_FRAME is already on in this process.
    let gated = std::env::var("BAREMETAL_TEXTURE_SWEEP_GATED").ok();
    let switch = baremetal_core::switches::TEXTURE_SWEEP_PER_FRAME.on();
    let expected = match gated.as_deref().map(str::trim) {
        Some("1") | Some("on") | Some("true") | Some("ON") | Some("TRUE") => true,
        Some(_) => false,
        None => switch,
    };
    assert_eq!(sweeps_per_frame(), expected);
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn texture_write_flags_follow_command_list_segments() {
    use crate::native::list::NativeList;
    use baremetal_metal::metal::Metal;

    let mut list = NativeList::<Metal>::default();
    list.fill(0x1000, 0, 1);
    assert!(!list.writes_texture_memory);
    list.copy_buffer_region(0x1000, 0x2000, 16);
    assert!(list.snapshot().writes_texture_memory);
    assert!(list.cut().writes_texture_memory);
    assert!(!list.writes_texture_memory);
    list.fill(0x1000, 8, 1);
    assert!(list.writes_texture_memory);
    list.reset();
    assert!(!list.writes_texture_memory);
}
