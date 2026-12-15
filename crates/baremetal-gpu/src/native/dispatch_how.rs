//! How a compute dispatch reached the glue (#15): a tag in place of the text that was formatted
//! for each dispatch and compared with `"indirect"`. The text is made only when a trace prints it.

use std::fmt;

/// The kind of a compute dispatch and its counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    /// `ExecuteIndirect`: the counts are in title memory.
    Indirect,
    /// `Dispatch` with group counts.
    Groups([u32; 3]),
    /// `DispatchX` with thread counts.
    Threads([u32; 3]),
}

/// The text the traces showed before the tag: `indirect`, `groups [x, y, z]`, `threads [x, y, z]`.
impl fmt::Display for How {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            How::Indirect => f.write_str("indirect"),
            How::Groups([x, y, z]) => write!(f, "groups [{x}, {y}, {z}]"),
            How::Threads(threads) => write!(f, "threads {threads:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::How;

    #[test]
    fn text_is_what_the_traces_had() {
        assert_eq!(How::Indirect.to_string(), "indirect");
        let [x, y, z] = [1u32, 2, 3];
        assert_eq!(
            How::Groups([x, y, z]).to_string(),
            format!("groups [{x}, {y}, {z}]")
        );
        let threads = [64u32, 1, 1];
        assert_eq!(
            How::Threads(threads).to_string(),
            format!("threads {threads:?}")
        );
    }
}
