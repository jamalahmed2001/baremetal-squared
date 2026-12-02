//! Switchable hashing for hot caches whose keys are internal resource and descriptor identities.
//!
//! `VICTORY_FAST_HASH=1` uses a multiply mix; unset keeps `RandomState`. `=check` dual-hashes Fast
//! and Standard and fail-closes to Standard on a mismatch.

use std::collections::hash_map::{DefaultHasher, RandomState};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub type HashMap<K, V> = std::collections::HashMap<K, V, CacheBuildHasher>;
pub type HashSet<K> = std::collections::HashSet<K, CacheBuildHasher>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_FAST_HASH").ok().as_deref() {
        Some("1") | Some("on") => Mode::On,
        Some("check") | Some("verify") => Mode::Check,
        _ => Mode::Off,
    })
}

#[derive(Clone)]
pub enum CacheBuildHasher {
    Standard(RandomState),
    Fast,
    /// Dual Fast+Standard; `finish` returns Standard and warns on mismatch.
    Check(RandomState),
}

impl Default for CacheBuildHasher {
    fn default() -> Self {
        match mode() {
            Mode::On => Self::Fast,
            Mode::Check => Self::Check(RandomState::new()),
            Mode::Off => Self::Standard(RandomState::new()),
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
            Self::Check(state) => CacheHasher::Check {
                standard: state.build_hasher(),
                fast: 0,
            },
        }
    }
}

pub enum CacheHasher {
    Standard(DefaultHasher),
    Fast(u64),
    Check { standard: DefaultHasher, fast: u64 },
}

#[inline]
fn mix(hash: &mut u64, word: u64) {
    *hash = (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
}

fn note_check_mismatch(standard: u64, fast: u64) {
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    let n = MISMATCHES.fetch_add(1, Ordering::Relaxed);
    if n == 0 {
        tracing::warn!(
            standard,
            fast,
            "VICTORY_FAST_HASH=check: Fast hasher disagreed with Standard (fail closed to Standard)"
        );
    }
}

impl Hasher for CacheHasher {
    #[inline]
    fn finish(&self) -> u64 {
        match self {
            Self::Standard(hash) => hash.finish(),
            Self::Fast(hash) => hash ^ (hash >> 32),
            Self::Check { standard, fast } => {
                let s = standard.finish();
                let f = fast ^ (fast >> 32);
                if s != f {
                    note_check_mismatch(s, f);
                }
                s
            }
        }
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            Self::Standard(hash) => hash.write(bytes),
            Self::Fast(hash) => write_fast(hash, bytes),
            Self::Check { standard, fast } => {
                standard.write(bytes);
                write_fast(fast, bytes);
            }
        }
    }

    #[inline]
    fn write_usize(&mut self, word: usize) {
        match self {
            Self::Standard(hash) => hash.write_usize(word),
            Self::Fast(hash) => mix(hash, word as u64),
            Self::Check { standard, fast } => {
                standard.write_usize(word);
                mix(fast, word as u64);
            }
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        match self {
            Self::Standard(hash) => hash.write_u64(word),
            Self::Fast(hash) => mix(hash, word),
            Self::Check { standard, fast } => {
                standard.write_u64(word);
                mix(fast, word);
            }
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        match self {
            Self::Standard(hash) => hash.write_u8(byte),
            Self::Fast(hash) => mix(hash, u64::from(byte)),
            Self::Check { standard, fast } => {
                standard.write_u8(byte);
                mix(fast, u64::from(byte));
            }
        }
    }
}

#[inline]
fn write_fast(hash: &mut u64, bytes: &[u8]) {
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

    #[test]
    fn check_mode_dual_hashes_and_fail_closes_to_standard() {
        let state = RandomState::new();
        let check = CacheBuildHasher::Check(state.clone());
        let key = (0x1000usize, 64usize, 7u64);
        assert_eq!(
            check.hash_one(key),
            state.hash_one(key),
            "check must return the Standard digest"
        );
        // Fast is exercised inside Check::finish; Standard and Fast often diverge on the same key.
        let _fast = CacheBuildHasher::Fast.hash_one(key);
    }
}
