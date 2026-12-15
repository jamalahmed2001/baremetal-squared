//! `BAREMETAL_TRACE_ROOT_MEMORY=<hash>,...` (diagnostic, off unless set): the words of a compute
//! root view as title memory holds them when the dispatch is recorded, for the `compute root`
//! line (#745). Eight dwords showed only the head of the FidelityFX upscaler's constants (its
//! scale factors and jitter); its sizes and reset flag (+0x48) sit past them. So up to [`BYTES`]
//! are read: the longest prefix of [`STEPS`] the host can read, as a view near the end of its
//! mapping cannot give all of them (`read` is false only when not even [`STEPS`]' last can be
//! read).

/// The most bytes read from a root view.
const BYTES: usize = 256;
/// The lengths tried, longest first.
const STEPS: [usize; 4] = [BYTES, 128, 64, 32];

/// Whether any of the view's memory could be read, and its first dwords (hex).
pub(super) fn view_words(address: u64) -> (bool, Vec<String>) {
    longest(|bytes| super::safe_read(address as *const u8, bytes))
}

/// The longest of [`STEPS`] `read` fills, as dwords; when none, `false` and [`STEPS`]' last as
/// zeros (the eight dwords the line always had).
fn longest(read: impl Fn(&mut [u8]) -> bool) -> (bool, Vec<String>) {
    let mut bytes = [0u8; BYTES];
    let got = STEPS.iter().copied().find(|&n| read(&mut bytes[..n]));
    let n = got.unwrap_or(STEPS[STEPS.len() - 1]);
    let words = bytes[..n]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| format!("{:08x}", u32::from_le_bytes(*c)))
        .collect();
    (got.is_some(), words)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader over `len` readable bytes holding their own index.
    fn memory(len: usize) -> impl Fn(&mut [u8]) -> bool {
        move |out: &mut [u8]| {
            if out.len() > len {
                return false;
            }
            for (i, b) in out.iter_mut().enumerate() {
                *b = i as u8;
            }
            true
        }
    }

    #[test]
    fn a_root_view_gives_its_first_256_bytes() {
        let (read, words) = longest(memory(4096));
        assert!(read);
        assert_eq!(words.len(), 64);
        assert_eq!(words[0], "03020100");
        // The upscaler's reset flag is at +0x48 of its constants: past the 32 bytes the line had.
        assert_eq!(words[0x48 / 4], "4b4a4948");
        assert_eq!(words[63], "fffefdfc");
    }

    #[test]
    fn a_view_near_the_end_of_its_mapping_gives_what_can_be_read() {
        let (read, words) = longest(memory(100));
        assert!(read);
        assert_eq!(words.len(), 16, "64 bytes: the longest step within 100");
        let (read, words) = longest(memory(40));
        assert!(read);
        assert_eq!(words.len(), 8);
    }

    #[test]
    fn an_unreadable_view_keeps_eight_zero_dwords() {
        let (read, words) = longest(memory(0));
        assert!(!read);
        assert_eq!(words, vec!["00000000"; 8]);
    }
}
