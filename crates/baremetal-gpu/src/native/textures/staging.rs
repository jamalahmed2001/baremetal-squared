//! Reads title texture memory and stages data for the host upload.
use super::*;

#[cfg(not(target_os = "macos"))]
type Bands = (Vec<Level>, u32);
#[cfg(not(target_os = "macos"))]
type Detiled = (Vec<Level>, u32, Result<(), String>);

impl Job {
    /// Reads its memory into `tiled` (kept from job to job: a fresh buffer each time maps and
    /// faults in new pages) and detiles it unless it is what the host texture holds.
    pub(super) fn read(&self, tiled: &mut Vec<u8>) -> Ready {
        let started = std::time::Instant::now();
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
        let changed = self.last != Some(hash);
        // #14: the part hashes of a change, recorded at its upload; with those of what the host
        // texture holds, only the parts that differ are detiled.
        let parts = self.parts.as_ref().filter(|_| changed).and_then(|before| {
            let parts = subresource::Parts::of(&self.layout, self.dimension, tiled.len())?;
            let now = parts.hash(tiled);
            Some((parts, before.clone(), now))
        });
        let hashed = started.elapsed();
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
        // The parts are narrowed against `self.last`: `sync_apply` drops them if that moved.
        #[cfg(target_os = "macos")]
        let narrowed = parts.as_ref().filter(|_| bands.is_none() && !(blank && self.uploaded_mips == 0)).and_then(
            |(parts, before, now)| {
                subresource::detile_parts(&self.layout, self.format, tiled, parts, before.as_deref()?, now, self.skip)
            },
        );
        #[cfg(target_os = "macos")]
        let row_base = (bands.is_some() || narrowed.is_some()).then_some(self.last).flatten();
        #[cfg(not(target_os = "macos"))]
        let (bands, narrowed): (Option<Bands>, Option<Detiled>) = (None, None);
        let levels = changed.then(|| {
            if let Some((bands, mips)) = bands {
                (bands, mips, Ok(()))
            } else if blank && self.uploaded_mips == 0 {
                // Guess, checked by `a_new_texture_reads_zero_after_filled_ones_were_released`
                // (baremetal-metal `tests/resources.rs`, #17): fresh host textures start zeroed
                // (`MTLStorageMode::Shared`; Metal does not document it), so a never-uploaded
                // all-zero texture needs neither staging allocation, CPU detile, nor `replaceRegion`.
                crate::native::dropped_work::ZERO_TEXTURE_READS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (Vec::new(), 0, Ok(()))
            } else if let Some(narrowed) = narrowed {
                narrowed
            } else {
                detile_changed_hint(
                    &self.layout,
                    self.dimension,
                    self.format,
                    tiled,
                    self.uploaded_mips,
                    self.skip,
                    changed && addressable && !blank,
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
            parts: parts.map(|(_, _, now)| (self.skip, now)),
            cost: [read, hashed - read, started.elapsed() - hashed],
        }
    }
}
