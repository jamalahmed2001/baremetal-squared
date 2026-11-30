//! `VICTORY_NATIVE_CENSUS_ONCE` (#128 / BareMetalVI #454): one descriptor census a frame instead
//! of one at every submission. The census ([`super::title::Title::keep_named`]) reads the records
//! of every table the submission's lists bind; it runs at the frame's `n mod s`-th submission
//! (`s`: the last frame's submission count), so successive frames visit every submission's
//! tables. Its names stay kept (out of the texture budget's reach) until the next census instead
//! of until their submission is with its queue.

#[cfg(target_os = "macos")]
use super::title::Title;
#[cfg(target_os = "macos")]
use std::collections::HashSet;
#[cfg(target_os = "macos")]
use victory_backend::resources::PresentBackend;

/// The state of the frame's census.
#[derive(Default)]
pub struct Census {
    frame: u64,
    seen: usize,
    last_count: usize,
    done: bool,
    #[cfg(target_os = "macos")]
    kept: HashSet<usize>,
}

impl Census {
    /// Whether the submission about to sync in frame `frame` takes the frame's census: the
    /// frame's `frame mod s`-th, `s` being the last frame's submissions.
    fn due(&mut self, frame: u64) -> bool {
        if self.frame != frame {
            self.last_count = self.seen.max(1);
            (self.frame, self.seen, self.done) = (frame, 0, false);
        }
        let position = self.seen;
        self.seen += 1;
        if self.done || position != (frame % self.last_count.max(1) as u64) as usize {
            return false;
        }
        self.done = true;
        true
    }
}

#[cfg(target_os = "macos")]
impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Whether the submission about to sync in frame `frame` takes the frame's census, and if so
    /// the previous census's names, to hand to [`Self::let_named_go`] before the new one.
    pub(super) fn census_due(&mut self, frame: u64) -> Option<HashSet<usize>> {
        self.census
            .due(frame)
            .then(|| std::mem::take(&mut self.census.kept))
    }

    /// Keeps `named` (the frame's census) until the next census.
    pub(super) fn census_keep(&mut self, named: HashSet<usize>) {
        self.census.kept = named;
    }

    /// Hands back the names the last census kept (names are no longer wanted).
    pub(super) fn census_release(&mut self) {
        if !self.census.kept.is_empty() {
            let kept = std::mem::take(&mut self.census.kept);
            self.let_named_go(kept);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Census;

    #[test]
    fn the_first_frame_numbered_zero_takes_the_census_without_a_count() {
        let mut c = Census::default();
        let taken: Vec<bool> = (0..3).map(|_| c.due(0)).collect();
        assert_eq!(taken, [true, false, false]);
    }

    #[test]
    fn one_submission_a_frame_takes_the_census_and_the_position_rotates() {
        let mut c = Census::default();
        // Frame 1: no count yet (1), so its first submission takes it.
        let taken: Vec<bool> = (0..4).map(|_| c.due(1)).collect();
        assert_eq!(taken, [true, false, false, false]);
        // Frame 2 of 4 submissions last frame: the third (2 mod 4).
        let taken: Vec<bool> = (0..4).map(|_| c.due(2)).collect();
        assert_eq!(taken, [false, false, true, false]);
        // Frame 5: 5 mod 4 = the second.
        let taken: Vec<bool> = (0..4).map(|_| c.due(5)).collect();
        assert_eq!(taken, [false, true, false, false]);
    }
}
