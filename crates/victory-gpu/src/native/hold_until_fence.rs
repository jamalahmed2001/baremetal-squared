//! Holding a retired pool-backed block from the allocator until the fence of its last
//! submission (`VICTORY_HOLD_UNTIL_FENCE`, baremetal #533 / #863).
//!
//! On the native host the GPU reaches a committed resource's or a heap's memory through
//! the pool table: a view wraps the pool's own mapping, and on macOS that mapping is the
//! shared page, so a command buffer still on the GPU stores the pool's bytes directly
//! (baremetal #533's evidence: allocator link nodes at pool-block tails zeroed while no CPU
//! thread touched the page, 0.5-3 s after the submission that named them). [`Memory`]'s drop
//! is the one point where such a block goes back to the title's allocator
//! (`RawMemory::drop` calls `XMemFree`), which reuses it at once - the late GPU store then
//! lands in whatever the allocator handed the block to next.
//!
//! The hold is the revalidation #533/#863 ask for: while the switch is on, a released block
//! whose pages lie in mapped pool memory is kept until the work submitted before its
//! release has finished, the same oracle and the same conservative mark the released-pool
//! and retired-span queues use ([`NativeHost::held_pools`], [`NativeHost::retired_spans`],
//! `pool_may_go`). Work submitted after the release cannot name the block: the host
//! cleared its heap entries when the resource went. The reuse happens later, never
//! differently - the block reaches the same allocator through the same
//! [`NativeHost::take_ready_memory`] drain, on a title thread outside `TITLE`.

/// Whether `VICTORY_HOLD_UNTIL_FENCE=1` holds retired pool-backed blocks until the fence
/// of their last submission. Read once (or overridden in tests).
pub(in crate::native) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_HOLD_UNTIL_FENCE").as_deref(), Ok("1")))
}

#[cfg(test)]
thread_local! {
    /// The switch a test drives ([`with_hold`]); `None` reads the real value.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `test` with the hold switched to `on`, whatever the environment says (tests only).
#[cfg(test)]
pub(in crate::native) fn with_hold<T>(on: bool, test: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_ON.set(self.0);
        }
    }
    let _reset = Reset(TEST_ON.replace(Some(on)));
    test()
}
