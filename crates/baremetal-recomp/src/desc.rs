//! The descriptor-site map of `BAREMETAL_DESC_SITES` (#536) as the lift takes it: the
//! record-copying stores of the title whose lifted code announces its writes.
//!
//! `examples/lift_input` byte-verifies the build's map
//! (`baremetal_game::DescriptorSites`, per-build data) against the image and writes
//! `<out.exe>.desc-sites`: one store a line, `rva base index disp` (hex, `0x`
//! optional, anything after the four words is a comment), the destination form in
//! x86 register numbers. `lift-split --desc-sites <file>` reads it back
//! ([`parse`]) and the lifter emits, right after each mapped store, a call to
//! `rt_desc_note` (rt.h) with the store's destination and width — the lifted
//! arm64 code then carries the instrument, which the load-time x86 patching of
//! the Rosetta host cannot reach (PR #794). Nothing is patched, so the map's
//! RVAs stay the image's own.
//!
//! [`DescSites::unnoted`] is how `lift-split` proves the whole map made it in:
//! every site must have been lifted as a store and been given its note, or the
//! lift fails rather than announce less than the map promises.

use std::sync::atomic::{AtomicBool, Ordering};

/// One record-copying store of the site map: its RVA and its destination's
/// base and index registers (x86 numbers, `0..16`) and displacement — the form
/// the lifter verifies before emitting the note.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescSite {
    pub rva: u32,
    pub base: u8,
    pub index: u8,
    pub disp: u8,
}

/// The image's site map, shared by the lift's threads: the sites sorted by RVA
/// and which of them a note has been emitted for.
#[derive(Debug)]
pub struct DescSites {
    sites: Vec<DescSite>,
    noted: Vec<AtomicBool>,
}

impl DescSites {
    pub fn new(mut sites: Vec<DescSite>) -> Self {
        sites.sort_by_key(|s| s.rva);
        sites.dedup_by(|a, b| a.rva == b.rva);
        let noted = (0..sites.len()).map(|_| AtomicBool::new(false)).collect();
        Self { sites, noted }
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// The mapped sites, sorted by RVA.
    pub fn sites(&self) -> &[DescSite] {
        &self.sites
    }

    /// The site at `rva`, if the map has one.
    pub fn site(&self, rva: u32) -> Option<&DescSite> {
        self.sites
            .binary_search_by_key(&rva, |s| s.rva)
            .ok()
            .map(|k| &self.sites[k])
    }

    /// Marks the site at `rva` as instrumented (the lifter, having emitted its note).
    pub fn note(&self, rva: u32) {
        if let Ok(k) = self.sites.binary_search_by_key(&rva, |s| s.rva) {
            self.noted[k].store(true, Ordering::Relaxed);
        }
    }

    /// The sites no note was emitted for: a map RVA that is not a lifted store.
    pub fn unnoted(&self) -> Vec<DescSite> {
        self.sites
            .iter()
            .zip(&self.noted)
            .filter(|(_, n)| !n.load(Ordering::Relaxed))
            .map(|(s, _)| *s)
            .collect()
    }
}

/// Parses a `.desc-sites` file: one store a line, `rva base index disp` (hex,
/// `0x` optional; anything after the four words is a comment; blank lines are
/// skipped). Empty input is the empty map.
pub fn parse(text: &str) -> Result<DescSites, String> {
    let mut sites = vec![];
    for (n, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(first) = words.first() else { continue };
        let parse = |w: &str, what: &str| {
            u64::from_str_radix(w.trim_start_matches("0x"), 16)
                .map_err(|e| format!("line {}: {what} {w:?}: {e}", n + 1))
        };
        if first.starts_with('#') {
            continue;
        }
        if words.len() < 4 {
            return Err(format!(
                "line {}: a site is `rva base index disp`, {} words",
                n + 1,
                words.len()
            ));
        }
        let [rva, base, index, disp] = [
            parse(words[0], "rva")?,
            parse(words[1], "base")?,
            parse(words[2], "index")?,
            parse(words[3], "disp")?,
        ];
        (|| {
            let rva = u32::try_from(rva).map_err(|_| "rva")?;
            let base = u8::try_from(base).map_err(|_| "base")?;
            let index = u8::try_from(index).map_err(|_| "index")?;
            let disp = u8::try_from(disp).map_err(|_| "disp")?;
            if base >= 16 || index >= 16 {
                return Err("a register number".to_owned());
            }
            sites.push(DescSite {
                rva,
                base,
                index,
                disp,
            });
            Ok(())
        })()
        .map_err(|what| format!("line {}: {what} is out of range", n + 1))?;
    }
    Ok(DescSites::new(sites))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_lift_input_format() {
        let sites = parse("0x4f6e257 8 1 0\n0xebba8 2 1 0 # the table-swap helper\n").unwrap();
        assert_eq!(
            sites.site(0x4f6e257),
            Some(&DescSite {
                rva: 0x4f6e257,
                base: 8,
                index: 1,
                disp: 0
            })
        );
        assert_eq!(
            sites.site(0xebba8),
            Some(&DescSite {
                rva: 0xebba8,
                base: 2,
                index: 1,
                disp: 0
            })
        );
        assert_eq!(sites.site(0x1), None);
        // 0x optional, blank lines skipped, the order free (sorted on read).
        let sites = parse("\n4f6e257 8 1 20\n").unwrap();
        assert_eq!(
            sites.site(0x4f6e257),
            Some(&DescSite {
                rva: 0x4f6e257,
                base: 8,
                index: 1,
                disp: 0x20
            })
        );
        assert!(parse("").unwrap().is_empty());
        assert!(parse("# a comment only\n").unwrap().is_empty());
    }

    #[test]
    fn rejects_a_malformed_or_out_of_range_line() {
        assert!(parse("4f6e257 8 1\n").unwrap_err().contains("3 words"));
        assert!(parse("4f6e257 8 1 zz\n").unwrap_err().contains("disp"));
        assert!(
            parse("4f6e257 8 1 100\n")
                .unwrap_err()
                .contains("out of range")
        );
        // 16 is not an x86 register number.
        assert!(
            parse("4f6e257 10 16 0\n")
                .unwrap_err()
                .contains("out of range")
        );
        assert!(
            parse("fffffffff 8 1 0\n")
                .unwrap_err()
                .contains("out of range")
        );
    }

    #[test]
    fn the_noted_flags_cover_exactly_the_map() {
        let sites = DescSites::new(vec![
            DescSite {
                rva: 0x30,
                base: 2,
                index: 1,
                disp: 0,
            },
            DescSite {
                rva: 0x10,
                base: 8,
                index: 1,
                disp: 0,
            },
            DescSite {
                rva: 0x20,
                base: 10,
                index: 8,
                disp: 0,
            },
        ]);
        // Duplicate RVAs are one site (the first, as the map writes them).
        let dup = DescSites::new(vec![
            DescSite {
                rva: 0x10,
                base: 2,
                index: 1,
                disp: 0,
            },
            DescSite {
                rva: 0x10,
                base: 8,
                index: 1,
                disp: 0,
            },
        ]);
        assert_eq!(dup.site(0x10).unwrap().base, 2);
        assert_eq!(sites.unnoted().len(), 3);
        sites.note(0x20);
        sites.note(0x10);
        assert_eq!(
            sites.unnoted(),
            vec![DescSite {
                rva: 0x30,
                base: 2,
                index: 1,
                disp: 0
            }]
        );
        sites.note(0x30);
        assert!(sites.unnoted().is_empty());
        // A note for an address outside the map is ignored.
        sites.note(0x40);
        assert!(sites.unnoted().is_empty());
    }
}
