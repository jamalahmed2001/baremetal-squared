//! Exceptions for title code on macOS: what `ntdll` does on Windows.
//!
//! An exception in title code (a fault the runtime catches, or a
//! `RaiseException`) becomes a Windows `EXCEPTION_RECORD` and `CONTEXT`, and
//! the dispatcher runs the same sequence Windows'
//! `KiUserExceptionDispatcher` does: the vectored
//! handlers, then structured exception handling over the mapped image's
//! `.pdata` and `.xdata` (language handlers such as `__C_specific_handler`,
//! `__try/__except` filters and `__finally` blocks), then the unhandled
//! exception filter. A handler that continues or an `__except` that is
//! taken ends in a jump to a `CONTEXT`.
//!
//! * [`context`]: the `CONTEXT` and `EXCEPTION_RECORD` layouts;
//! * [`unwind`]: function tables and the unwinder;
//! * `dispatch`: the dispatcher and `RaiseException`. Recompiled code raises its
//!   exceptions through the runtime (`baremetal-rt`), which calls [`raise_record`].

pub mod context;
pub mod unwind;

mod dispatch;
pub mod fault_stack;

pub use dispatch::{
    Handler, add_vectored_handler, backtrace, raise_record, raise_record_continuable,
    remove_vectored_handler, set_fatal_hook, set_unhandled_filter,
};

/// The functions title code calls (bound by name in `baremetal-hle`).
pub mod api {
    pub use super::dispatch::api::*;
}
