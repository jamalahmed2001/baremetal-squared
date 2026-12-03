//! Reads title texture memory and stages data for the host upload.
use super::*;

impl Job {
    /// Reads its memory into `tiled` (kept from job to job: a fresh buffer each time maps and
    /// faults in new pages) and detiles it unless it is what the host texture holds.
    pub(super) fn read(&self, tiled: &mut Vec<u8>) -> Ready {
        let started = std::time::Instant::now();
        #[cfg(target_os = "macos")]
        super::texdrop_probe::note_host_read(self.key);
        // Sampled before the whole read: a write between the two is then a change to the next
        // probe, not part of what it compares with.
        let probe = probe_hash(
            Some(&self.pools),
            self.memory,
            self.size,
            Some(&self.layout),
            false,
            self.partial,
            tiled,
        );
        if tiled.len() < self.size {
            tiled.resize(self.size, 0);
        }
        let tiled = &mut tiled[..self.size];
        let unreadable = read_into(Some(&self.pools), self.memory, tiled, self.partial);
        let read = started.elapsed();
        let hash = crate::native::content_hash::hash(tiled);
        let hashed = started.elapsed();
        let changed = self.last != Some(hash);
        let addressable = self.layout.addressable();
        let blank = changed && addressable && is_all_zero(tiled);
        #[cfg(target_os = "macos")]
        let mut comparison = self
            .snapshot
            .as_ref()
            .filter(|_| changed)
            .map(|snapshot| snapshot.compare(self, tiled, unreadable, blank));
        #[cfg(target_os = "macos")]
        let bands = comparison.as_mut().and_then(|c| c.bands.take());
        #[cfg(target_os = "macos")]
        let row_base = bands.as_ref().and(self.last);
        #[cfg(not(target_os = "macos"))]
        let bands: Option<(Vec<Level>, u32)> = None;
        let levels = changed.then(|| {
            if let Some((bands, mips)) = bands {
                (bands, mips, Ok(()))
            } else if blank && self.uploaded_mips == 0 {
                // Guess: fresh host textures start zeroed (`MTLStorageMode::Shared`; Metal does not
                // document it, see docs/native-host.md), so a never-uploaded
                // all-zero texture needs neither staging allocation, CPU detile, nor `replaceRegion`.
                (Vec::new(), 0, Ok(()))
            } else {
                detile_changed(
                    &self.layout,
                    self.dimension,
                    self.format,
                    tiled,
                    self.uploaded_mips,
                    self.skip,
                )
            }
        });
        Ready {
            #[cfg(target_os = "macos")]
            comparison,
            #[cfg(target_os = "macos")]
            row_base,
            key: self.key,
            serial: self.serial,
            bytes: self.size,
            hash,
            probe,
            unreadable,
            blank,
            levels,
            cost: [read, hashed - read, started.elapsed() - hashed],
        }
    }
}
