//! Stopping a title thread: `SuspendThread` on a Mach thread port. The registers of
//! the title are the lifted code's `Cpu`, not the thread's: stopping works, reading
//! the title's registers does not.

use super::seh::context::Context;

unsafe extern "C" {
    fn mach_thread_self() -> u32;
    fn thread_suspend(thread: u32) -> i32;
    fn thread_resume(thread: u32) -> i32;
}

/// The Mach port of a thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadPort(u32);

impl ThreadPort {
    /// The calling thread's port (a send right; kept for the process's life).
    pub fn current() -> ThreadPort {
        // SAFETY: no arguments.
        ThreadPort(unsafe { mach_thread_self() })
    }

    /// Mach send right for `thread_info` / suspend.
    pub fn raw(self) -> u32 {
        self.0
    }

    pub fn suspend(&self) -> bool {
        // SAFETY: a thread port of this process.
        unsafe { thread_suspend(self.0) == 0 }
    }

    pub fn resume(&self) -> bool {
        // SAFETY: as above.
        unsafe { thread_resume(self.0) == 0 }
    }

    /// There is no guest `rip` to read from the host thread.
    pub fn rip(&self) -> Option<u64> {
        None
    }

    /// The registers of a suspended thread, as a `CONTEXT`: not available (see the module comment).
    pub fn context(&self, _ctx: &mut Context) -> bool {
        false
    }
}
