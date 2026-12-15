//! Why the native host could not prepare one command (#15). [`super::host::NativeHost::execute`]
//! picks how to drop the command from [`Cause`], not from the end of the error message.

use std::fmt;

/// What made a command fail to prepare. Each cause is dropped and counted on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// A draw or dispatch reads a root parameter the title never set.
    NeverSet,
    /// The command names title memory outside every mapped pool.
    NotMapped,
    /// Anything else the host cannot give the command.
    Other,
}

/// A preparation error: its [`Cause`] and the message the logs show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepError {
    pub cause: Cause,
    message: String,
}

impl PrepError {
    /// Root parameter `slot` was never set.
    pub fn never_set(slot: impl fmt::Display) -> Self {
        Self {
            cause: Cause::NeverSet,
            message: format!("root parameter {slot} was never set"),
        }
    }

    /// `[addr, addr + len)` is not in a mapped pool.
    pub fn not_mapped(addr: u64, len: u64) -> Self {
        Self {
            cause: Cause::NotMapped,
            message: format!("title address {addr:#x}+{len:#x} is not in a mapped pool"),
        }
    }
}

impl fmt::Display for PrepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PrepError {}

/// Errors of the helpers that still return text are [`Cause::Other`].
impl From<String> for PrepError {
    fn from(message: String) -> Self {
        Self {
            cause: Cause::Other,
            message,
        }
    }
}

impl From<PrepError> for String {
    fn from(e: PrepError) -> Self {
        e.message
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_keep_the_text_the_logs_had() {
        let e = PrepError::never_set(255u8);
        assert_eq!(e.cause, Cause::NeverSet);
        assert_eq!(e.to_string(), "root parameter 255 was never set");
        let e = PrepError::not_mapped(0x7000_0000, 0x10);
        assert_eq!(e.cause, Cause::NotMapped);
        assert_eq!(
            e.to_string(),
            "title address 0x70000000+0x10 is not in a mapped pool"
        );
    }

    #[test]
    fn text_errors_are_other_and_convert_back() {
        let e = PrepError::from("a buffer was not made".to_owned());
        assert_eq!(e.cause, Cause::Other);
        assert_eq!(String::from(e), "a buffer was not made");
    }

    #[test]
    fn a_message_with_the_old_suffix_is_not_classified_by_text() {
        // The old code matched `ends_with("was never set")`: an unrelated message ending so was
        // counted as an unset root. A text error is now always `Other`.
        let e = PrepError::from("root parameter 3 was never set".to_owned());
        assert_eq!(e.cause, Cause::Other);
    }
}
