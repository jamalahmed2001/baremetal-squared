//! Clock input for the auto-exposure pass. Adapted from the GPL-3.0 Halfwave fork (#627).

use baremetal_shader::emit::Options;
use std::sync::atomic::{AtomicU32, Ordering};

const STOCK_STEP: f32 = 1.0 / 15.0;
const SHADER: &str = "00fae01469d3945d";
static STEP: AtomicU32 = AtomicU32::new(STOCK_STEP.to_bits());

pub(crate) fn configure(container: &[u8], mut options: Options) -> Options {
    if cfg!(target_os = "macos")
        && baremetal_core::switch_on!(baremetal_core::switches::EXPOSURE_REALTIME)
    {
        let hash = blake3::hash(container).to_hex();
        options.frame_seconds_at = step_offset(&hash[..16]);
    }
    options
}

fn step_offset(hash: &str) -> Option<u32> {
    (hash == SHADER).then_some(0x3a4)
}

#[cfg(target_os = "macos")]
pub(super) fn presented() {
    use std::sync::Mutex;
    use std::time::Instant;

    if baremetal_core::switch_on!(baremetal_core::switches::EXPOSURE_REALTIME) {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some(previous) = last.replace(now) {
            STEP.store(
                clamp(now.duration_since(previous).as_secs_f32()).to_bits(),
                Ordering::Relaxed,
            );
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn clamp(seconds: f32) -> f32 {
    seconds.clamp(1.0 / 60.0, 1.0)
}

pub(super) fn step_bits() -> u32 {
    STEP.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exposure_shader_reads_the_measured_interval() {
        assert_eq!(step_offset("00fae01469d3945d"), Some(0x3a4));
        assert_eq!(step_offset("42ac930cbc57650f"), None);
        assert_eq!(clamp(0.001), 1.0 / 60.0);
        assert_eq!(clamp(0.25), 0.25);
        assert_eq!(clamp(4.0), 1.0);
    }
}
