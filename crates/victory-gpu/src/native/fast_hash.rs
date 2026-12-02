//! Switchable hashing for hot caches whose keys are internal resource and descriptor identities.
//!
//! `VICTORY_FAST_HASH=1` uses a multiply mix; unset keeps `RandomState`. `=check` keeps the
//! standard hasher (fail closed) so map identity never flips under verify.

use std::collections::hash_map::{DefaultHasher, RandomState};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

pub type HashMap<K, V> = std::collections::HashMap<K, V, CacheBuildHasher>;
pub type HashSet<K> = std::collections::HashSet<K, CacheBuildHasher>;

#[derive(Clone)]
pub enum CacheBuildHasher {
    Standard(RandomState),
    Fast,
}

fn fast_enabled() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| match std::env::var("VICTORY_FAST_HASH").ok().as_deref() {
        Some("1") | Some("on") => true,
        Some("check") | Some("verify") => {
            tracing::warn!("VICTORY_FAST_HASH=check keeps the standard hasher (fail closed)");
            false
        }
        _ => false,
    })
}

impl Default for CacheBuildHasher {
    fn default() -> Self {
        if fast_enabled() {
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
            Self::Fast => CacheHasher::Fast(0),
        }
    }
}

pub enum CacheHasher {
    Standard(DefaultHasher),
    Fast(u64),
}

#[inline]
fn mix(hash: &mut u64, word: u64) {
    *hash = (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
}

impl Hasher for CacheHasher {
    #[inline]
    fn finish(&self) -> u64 {
        match self {
            Self::Standard(hash) => hash.finish(),
            Self::Fast(hash) => hash ^ (hash >> 32),
        }
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            Self::Standard(hash) => hash.write(bytes),
            Self::Fast(hash) => {
                let (words, tail) = bytes.as_chunks::<8>();
                for word in words {
                    mix(hash, u64::from_ne_bytes(*word));
                }
                if !tail.is_empty() {
                    let mut word = [0; 8];
                    word[..tail.len()].copy_from_slice(tail);
                    mix(hash, u64::from_ne_bytes(word));
                }
            }
        }
    }

    #[inline]
    fn write_usize(&mut self, word: usize) {
        match self {
            Self::Standard(hash) => hash.write_usize(word),
            Self::Fast(hash) => mix(hash, word as u64),
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        match self {
            Self::Standard(hash) => hash.write_u64(word),
            Self::Fast(hash) => mix(hash, word),
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        match self {
            Self::Standard(hash) => hash.write_u8(byte),
            Self::Fast(hash) => mix(hash, u64::from(byte)),
        }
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
        let ticket = 0x1_0000_0001u64;
        assert_eq!(cache.hash_one(buffer), state.hash_one(buffer));
        assert_eq!(cache.hash_one(record), state.hash_one(record));
        assert_eq!(cache.hash_one(ticket), state.hash_one(ticket));
    }

    #[test]
    fn fast_hasher_is_deterministic() {
        let a = CacheBuildHasher::Fast.hash_one((0x1000usize, 64usize));
        let b = CacheBuildHasher::Fast.hash_one((0x1000usize, 64usize));
        assert_eq!(a, b);
        assert_ne!(a, CacheBuildHasher::Fast.hash_one((0x1000usize, 65usize)));
    }
}
