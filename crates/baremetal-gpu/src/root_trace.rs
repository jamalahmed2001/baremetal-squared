//! `BAREMETAL_TRACE_ROOT_SIGNATURES=1` (or `BAREMETAL_TRACE_DESCRIPTORS`): each distinct root
//! signature the title creates, once, with its version and every table range's flags (#15).
//!
//! Whether a range's descriptors are static or volatile decides when the host may read them:
//! static descriptors are written by the time their table is set and do not change until the GPU
//! is done, volatile ones may change until submission (root signature 1.1, `D3D12_DESCRIPTOR_RANGE_FLAGS`;
//! a 1.0 signature's are all volatile). The host mirrors tables at submission and checks bound
//! tables again at every draw (`remirror_tables`); this says which ranges the title declared as what.
//!
//! The blob is the serialized form (`RTS0`), raw or as a part of a `DXBC` container: a 24-byte
//! header (version, parameter count and offset, static sampler count and offset, flags), then a
//! 12-byte entry a parameter (type, visibility, body offset). A table's body is its range count and
//! offset; a range is type, count, base, space, then (1.1 only) flags, then its offset in the table.

/// A table range as the blob holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    /// 0 SRV, 1 UAV, 2 CBV, 3 sampler.
    pub kind: u32,
    /// `u32::MAX`: unbounded.
    pub count: u32,
    pub base: u32,
    pub space: u32,
    /// `None` in a 1.0 signature (all volatile).
    pub flags: Option<u32>,
    /// `u32::MAX`: appended after the previous range.
    pub offset: u32,
}

/// A root parameter: a table's ranges, or another kind with its type number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Param {
    Table(Vec<Range>),
    /// 1 constants, 2 CBV, 3 SRV, 4 UAV (root descriptors) and their 1.1 flags if any.
    Other { kind: u32, flags: Option<u32> },
}

/// A parsed root signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    /// 1 for 1.0, 2 for 1.1.
    pub version: u32,
    pub flags: u32,
    pub params: Vec<Param>,
}

fn word(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// The `RTS0` part of a `DXBC` container, or the bytes themselves.
fn rts0(bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(b"DXBC") {
        return Some(bytes);
    }
    let parts = word(bytes, 28)? as usize;
    (0..parts.min(64)).find_map(|i| {
        let at = word(bytes, 32 + 4 * i)? as usize;
        let size = word(bytes, at + 4)? as usize;
        (bytes.get(at..at + 4)? == b"RTS0").then(|| bytes.get(at + 8..at + 8 + size)).flatten()
    })
}

/// Reads a serialized root signature; `None` if it is not one.
pub fn parse(bytes: &[u8]) -> Option<Parsed> {
    let b = rts0(bytes)?;
    let version = word(b, 0)?;
    if !(1..=2).contains(&version) {
        return None;
    }
    let (n, params_at, flags) = (word(b, 4)? as usize, word(b, 8)? as usize, word(b, 20)?);
    if n > 4096 {
        return None;
    }
    let range_size = if version == 1 { 20 } else { 24 };
    let mut params = Vec::with_capacity(n);
    for i in 0..n {
        let e = params_at + 12 * i;
        let (kind, body) = (word(b, e)?, word(b, e + 8)? as usize);
        params.push(match kind {
            0 => {
                let (count, ranges_at) = (word(b, body)? as usize, word(b, body + 4)? as usize);
                if count > 4096 {
                    return None;
                }
                let ranges = (0..count)
                    .map(|r| {
                        let at = ranges_at + range_size * r;
                        Some(Range {
                            kind: word(b, at)?,
                            count: word(b, at + 4)?,
                            base: word(b, at + 8)?,
                            space: word(b, at + 12)?,
                            flags: if version == 2 { Some(word(b, at + 16)?) } else { None },
                            offset: word(b, at + range_size - 4)?,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                Param::Table(ranges)
            }
            // Root descriptors: register, space, then (1.1) flags.
            2..=4 => Param::Other { kind, flags: if version == 2 { Some(word(b, body + 8)?) } else { None } },
            k => Param::Other { kind: k, flags: None },
        });
    }
    Some(Parsed { version, flags, params })
}

/// How a range's descriptors may change: what the flags make of them (1.0: volatile).
pub fn descriptors(range: &Range) -> &'static str {
    match range.flags {
        None => "volatile (1.0)",
        Some(f) if f & 1 != 0 => "volatile",
        Some(_) => "static",
    }
}

/// One line for the log: version, flags, then each parameter.
pub fn describe(p: &Parsed) -> String {
    let kind = |k: u32| ["SRV", "UAV", "CBV", "sampler"].get(k as usize).copied().unwrap_or("?");
    let n = |v: u32| if v == u32::MAX { "unbounded".to_string() } else { v.to_string() };
    let params: Vec<String> = p
        .params
        .iter()
        .enumerate()
        .map(|(i, param)| match param {
            Param::Table(ranges) => {
                let rs: Vec<String> = ranges
                    .iter()
                    .map(|r| {
                        format!(
                            "{} {} at {} space {} offset {} flags {} ({})",
                            kind(r.kind),
                            n(r.count),
                            r.base,
                            r.space,
                            n(r.offset),
                            r.flags.map_or("-".to_string(), |f| format!("{f:#x}")),
                            descriptors(r)
                        )
                    })
                    .collect();
                format!("{i}: table [{}]", rs.join("; "))
            }
            Param::Other { kind, flags } => {
                let what = ["table", "constants", "CBV", "SRV", "UAV"].get(*kind as usize).copied().unwrap_or("?");
                format!("{i}: {what}{}", flags.map_or(String::new(), |f| format!(" flags {f:#x}")))
            }
        })
        .collect();
    format!("version 1.{} flags {:#x} | {}", p.version - 1, p.flags, params.join(" | "))
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("BAREMETAL_TRACE_ROOT_SIGNATURES").is_some_and(|v| !v.is_empty() && v != "0")
            || crate::native::descriptor_trace::on()
    })
}

/// The title created a root signature from `blob`: logged once per distinct blob with the switch.
pub(crate) fn created(blob: &[u8]) {
    if !on() {
        return;
    }
    use std::hash::{Hash, Hasher};
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    blob.hash(&mut h);
    let key = h.finish();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.get_or_insert_default().insert(key) {
        return;
    }
    let n = seen.as_ref().map_or(0, |s| s.len());
    drop(seen);
    match parse(blob) {
        Some(p) => tracing::info!(n, key = format_args!("{key:016x}"), size = blob.len(), "root signature: {}", describe(&p)),
        None => tracing::warn!(n, key = format_args!("{key:016x}"), size = blob.len(), "root signature not understood"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A 1.1 blob of a table (a static SRV range and a volatile unbounded one), a CBV and constants.
    fn blob11() -> Vec<u8> {
        let mut w = vec![2, 3, 24, 0, 0, 0x10];
        // Entries at 24: table body at 60, CBV body at 116, constants body at 128.
        w.extend([0, 0, 60, 2, 0, 116, 1, 0, 128]);
        // Table body at 60: two ranges at 68.
        w.extend([2, 68]);
        w.extend([0, 4, 0, 0, 0, 0]);
        w.extend([0, u32::MAX, 4, 1, 1, u32::MAX]);
        // CBV body at 116: register 0, space 0, flags 2 (data volatile).
        w.extend([0, 0, 2]);
        // Constants body at 128.
        w.extend([3, 0, 8]);
        words(&w)
    }

    #[test]
    fn a_1_1_blob_gives_each_ranges_flags() {
        let p = parse(&blob11()).expect("a 1.1 blob");
        assert_eq!(p.version, 2);
        assert_eq!(p.flags, 0x10);
        let Param::Table(ranges) = &p.params[0] else { panic!("a table first") };
        assert_eq!(ranges.len(), 2);
        assert_eq!((ranges[0].count, ranges[0].flags, descriptors(&ranges[0])), (4, Some(0), "static"));
        assert_eq!((ranges[1].count, ranges[1].flags, descriptors(&ranges[1])), (u32::MAX, Some(1), "volatile"));
        assert_eq!(p.params[1], Param::Other { kind: 2, flags: Some(2) });
        assert_eq!(p.params[2], Param::Other { kind: 1, flags: None });
        let line = describe(&p);
        assert!(line.starts_with("version 1.1 flags 0x10 | 0: table [SRV 4 at 0 space 0 offset 0 flags 0x0 (static); SRV unbounded at 4 space 1 offset unbounded flags 0x1 (volatile)]"), "{line}");
    }

    #[test]
    fn a_blob_in_a_container_and_a_1_0_blob_read_too() {
        // 1.0: one table of one CBV range (20 bytes, no flags).
        let raw = words(&[1, 1, 24, 0, 0, 0, 0, 0, 36, 1, 44, 2, 1, 3, 0, 0]);
        let p = parse(&raw).expect("a 1.0 blob");
        let Param::Table(r) = &p.params[0] else { panic!() };
        assert_eq!((r[0].kind, r[0].base, r[0].flags, descriptors(&r[0])), (2, 3, None, "volatile (1.0)"));
        // The same as the RTS0 part of a DXBC container.
        let mut c = b"DXBC".to_vec();
        c.extend([0u8; 16]);
        c.extend(words(&[1, 0, 1, 36]));
        c.extend(b"RTS0");
        c.extend(words(&[raw.len() as u32]));
        c.extend(&raw);
        assert_eq!(parse(&c), Some(p));
        assert_eq!(parse(&words(&[7, 0, 24, 0, 0, 0])), None);
        assert_eq!(parse(&[1, 2]), None);
    }
}
