//! Switchable hashing for hot caches whose keys are internal resource and descriptor identities.

use std::collections::hash_map::{DefaultHasher, RandomState};
use std::hash::{BuildHasher, BuildHasherDefault, Hasher};
use std::sync::OnceLock;

pub type HashMap<K, V> = std::collections::HashMap<K, V, CacheBuildHasher>;
pub type HashSet<K> = std::collections::HashSet<K, CacheBuildHasher>;

/// Unconditional Fx-style multiply-rotate hasher for internal integer and address keys.
#[derive(Default)]
pub struct FxHasher(u64);

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
pub type FxHashSet<K> = std::collections::HashSet<K, FxBuildHasher>;

impl FxHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Feed high bits back into the bucket index for aligned addresses.
        self.0 ^ (self.0 >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.mix(u64::from_ne_bytes(*word));
        }
        if !tail.is_empty() {
            let mut word = [0; 8];
            word[..tail.len()].copy_from_slice(tail);
            self.mix(u64::from_ne_bytes(word));
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) { self.mix(u64::from(byte)); }
    #[inline]
    fn write_u16(&mut self, word: u16) { self.mix(u64::from(word)); }
    #[inline]
    fn write_u32(&mut self, word: u32) { self.mix(u64::from(word)); }
    #[inline]
    fn write_u64(&mut self, word: u64) { self.mix(word); }
    #[inline]
    fn write_usize(&mut self, word: usize) { self.mix(word as u64); }
}

#[derive(Clone)]
pub enum CacheBuildHasher {
    Standard(RandomState),
    Fast,
}

impl Default for CacheBuildHasher {
    fn default() -> Self {
        static FAST: OnceLock<bool> = OnceLock::new();
        if *FAST.get_or_init(|| crate::switches::FAST_HASH.value() == "1") {
            Self::Fast
        } else {
            Self::Standard(RandomState::new())
        }
    }
}

impl BuildHasher for CacheBuildHasher {
    type Hasher = CacheHasher;

    #[inline]
    fn build_hasher(&self) -> CacheHasher {
        match self {
            Self::Standard(state) => CacheHasher::Standard(state.build_hasher()),
            Self::Fast => CacheHasher::Fast(FxHasher::default()),
        }
    }
}

pub enum CacheHasher {
    Standard(DefaultHasher),
    Fast(FxHasher),
}

impl Hasher for CacheHasher {
    #[inline]
    fn finish(&self) -> u64 {
        match self {
            Self::Standard(hash) => hash.finish(),
            Self::Fast(hash) => hash.finish(),
        }
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            Self::Standard(hash) => hash.write(bytes),
            Self::Fast(hash) => hash.write(bytes),
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        match self { Self::Standard(h) => h.write_u8(byte), Self::Fast(h) => h.write_u8(byte) }
    }
    #[inline]
    fn write_u16(&mut self, word: u16) {
        match self { Self::Standard(h) => h.write_u16(word), Self::Fast(h) => h.write_u16(word) }
    }
    #[inline]
    fn write_u32(&mut self, word: u32) {
        match self { Self::Standard(h) => h.write_u32(word), Self::Fast(h) => h.write_u32(word) }
    }
    #[inline]
    fn write_u64(&mut self, word: u64) {
        match self { Self::Standard(h) => h.write_u64(word), Self::Fast(h) => h.write_u64(word) }
    }
    #[inline]
    fn write_usize(&mut self, word: usize) {
        match self { Self::Standard(h) => h.write_usize(word), Self::Fast(h) => h.write_usize(word) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_mode_matches_random_state_for_cache_keys() {
        let state = RandomState::new();
        let cache = CacheBuildHasher::Standard(state.clone());
        let buffer = (0x4000usize, 4096usize, 42usize, true);
        let record = [3u8; 12];
        let ticket = 0x0001_0000_0001_u64;
        let ints = (7u16, 42u32, -3i32, -9i64);
        assert_eq!(cache.hash_one(buffer), state.hash_one(buffer));
        assert_eq!(cache.hash_one(record), state.hash_one(record));
        assert_eq!(cache.hash_one(ticket), state.hash_one(ticket));
        assert_eq!(cache.hash_one(ints), state.hash_one(ints));
    }

    #[test]
    fn fast_mode_matches_fx_build_hasher() {
        let fx = FxBuildHasher::default();
        let fast = CacheBuildHasher::Fast;
        let key = (0x0001_0000_u64, 42usize, 7u32);
        assert_eq!(fast.hash_one(key), fx.hash_one(key));
    }
}
