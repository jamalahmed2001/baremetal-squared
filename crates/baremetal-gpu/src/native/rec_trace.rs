//! `BAREMETAL_TRACE_RECORDS=<hash>[,<hash>...]|1` (diagnostic, off unless set): the group counts of
//! indirect compute dispatches as the GPU has them when the dispatch is reached, also for those
//! the host drops (no host pipeline). The host copies, on the GPU and in queue order right before
//! the dispatch, the first record (3 dwords) and the count dword if there is one, reads them back
//! two presents later and counts by program: runs, runs with no groups, groups (a count of 0
//! makes no groups). Every 64 presents one line `BAREMETAL_TRACE_RECORDS: <hash> <state> runs N
//! zero N groups N | ...`, largest first. Reading the records when the frame is done (as
//! `BAREMETAL_TRACE_INDIRECT_GPU` and the flow trace do) misses records the title writes again or
//! clears later in the frame.
//!
//! The texture starts filled with [`UNWRITTEN`], and a frame is read only once none of its rows
//! still holds it: reading after a fixed number of presents read rows the GPU had not copied yet
//! (it runs seconds behind presents in a world load), which counted as no groups. A frame still
//! unwritten after [`TRIES`] presents counts its unwritten rows as `unread`.

use super::glue::{MetalList, MetalTitle};
use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
use baremetal_metal::metal::Metal;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::OnceLock;

type Texture = <Metal as ResourceBackend>::Texture;

/// Records a frame copies at most (rows of its texture).
const ROWS: usize = 2048;
/// Dwords a row holds: 8 of the record, 8 of the count (each from its 16-byte unit down).
const WORDS: usize = 16;
/// What a row holds until the GPU copies into it (no record has groups this large).
const UNWRITTEN: u32 = u32::MAX;
/// Presents a frame is read again while rows are unwritten, before they count as `unread`.
const TRIES: u32 = 120;

pub(super) fn is_enabled() -> bool {
    filter().is_some()
}

/// `None` off; `Some(empty)` every program; else the hashes followed (prefixes of 8+ digits).
fn filter() -> Option<&'static Vec<String>> {
    static F: OnceLock<Option<Vec<String>>> = OnceLock::new();
    F.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_RECORDS").ok().filter(|v| !v.is_empty() && v != "0")?;
        Some(if v == "1" { Vec::new() } else { v.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect() })
    })
    .as_ref()
}

struct Row {
    hash: String,
    state: &'static str,
    rec_skip: usize,
    count_skip: Option<usize>,
}

struct Frame {
    frame: u64,
    tex: Rc<Texture>,
    rows: Vec<Row>,
    /// Reads that found rows unwritten.
    tries: u32,
}

#[derive(Default)]
struct State {
    presents: u64,
    open: Option<Frame>,
    done: Vec<Frame>,
    /// (hash, state) -> runs, zero, groups, unread.
    totals: HashMap<(String, &'static str), [u64; 4]>,
    /// Dispatches past [`ROWS`] in a frame, not copied.
    over: u64,
}

// SAFETY: only touched while the title is held, like the title's own `Rc`s.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Right before indirect dispatch `hashes` (its stage hashes, `compute <hash>`) on `l`, whose first
/// record is at title address `record` and count (if any) at `count`; `state` "ran" or "dropped".
pub(super) fn note(t: &mut MetalTitle, l: &mut MetalList, hashes: &[String], record: u64, count: Option<u64>, state: &'static str) {
    let Some(filter) = filter() else { return };
    let Some(hash) = hashes.iter().find_map(|h| h.strip_prefix("compute ")) else { return };
    if !filter.is_empty() && !filter.iter().any(|f| hash.starts_with(f.as_str())) {
        return;
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = st.get_or_insert_default();
    if st.open.as_ref().is_some_and(|f| f.frame != st.presents) {
        let f = st.open.take().unwrap();
        st.done.push(f);
    }
    if st.open.is_none() {
        let mut desc = TextureDesc::d2(Format::R32Uint, WORDS, ROWS);
        desc.mips = 1;
        let Ok(tex) = t.host.texture(&desc) else { return };
        let fill = UNWRITTEN.to_le_bytes().repeat(WORDS * ROWS);
        t.host.backend.upload_texture(&tex, 0, 0, &fill, WORDS * 4, fill.len());
        st.open = Some(Frame { frame: st.presents, tex, rows: Vec::new(), tries: 0 });
    }
    let f = st.open.as_mut().unwrap();
    let row = f.rows.len();
    if row >= ROWS {
        st.over += 1;
        return;
    }
    let copy = |l: &mut MetalList, at: u64, x: usize| {
        let start = at & !15;
        l.list.copy_buffer_to_texture(start, 32, 32, 32, [8, 1, 1], &f.tex, 0, 0, [x, row, 0]);
        ((at - start) / 4) as usize
    };
    let rec_skip = copy(l, record, 0);
    let count_skip = count.map(|c| copy(l, c, 8));
    f.rows.push(Row { hash: hash.to_owned(), state, rec_skip, count_skip });
}

/// At each present: read back the frames the GPU is done with, and log the totals now and then.
pub(super) fn present(t: &mut MetalTitle) {
    if filter().is_none() {
        return;
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = st.get_or_insert_default();
    st.presents += 1;
    let now = st.presents;
    let (ready, keep): (Vec<Frame>, Vec<Frame>) = std::mem::take(&mut st.done).into_iter().partition(|f| f.frame + 2 <= now);
    st.done = keep;
    for mut f in ready {
        let mut raw = vec![0u8; WORDS * 4 * ROWS];
        let n = raw.len();
        t.host.backend.read_texture(&f.tex, 0, 0, &mut raw, WORDS * 4, n);
        let read = read_rows(&f.rows, &raw);
        // Rows the GPU has not copied yet: read the frame again at a later present.
        if read.iter().any(Option::is_none) && f.tries < TRIES {
            f.tries += 1;
            st.done.push(f);
            continue;
        }
        for (r, g) in f.rows.iter().zip(read) {
            let e = st.totals.entry((r.hash.clone(), r.state)).or_default();
            e[0] += 1;
            match g {
                Some(g) => {
                    e[1] += u64::from(g == 0);
                    e[2] += g;
                }
                None => e[3] += 1,
            }
        }
    }
    if now.is_multiple_of(64) && !st.totals.is_empty() {
        let mut v: Vec<_> = st.totals.iter().collect();
        v.sort_by(|a, b| b.1[2].cmp(&a.1[2]).then(a.0.cmp(b.0)));
        let lines: Vec<String> =
            v.iter().take(160).map(|((h, s), [r, z, g, u])| format!("{h} {s} runs {r} zero {z} groups {g} unread {u}")).collect();
        tracing::info!(
            present = now,
            over_cap = st.over,
            "BAREMETAL_TRACE_RECORDS (first record of each dispatch): {}",
            lines.join(" | ")
        );
    }
}

/// Each row's groups as read back, or `None` while it still holds [`UNWRITTEN`] (not copied yet).
fn read_rows(rows: &[Row], raw: &[u8]) -> Vec<Option<u64>> {
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let w = |k: usize| u32::from_le_bytes(raw[(i * WORDS + k) * 4..][..4].try_into().unwrap());
            let rec = [w(r.rec_skip), w(r.rec_skip + 1), w(r.rec_skip + 2)];
            let count = r.count_skip.map(|c| w(8 + c));
            (!rec.contains(&UNWRITTEN) && count != Some(UNWRITTEN)).then(|| groups(rec, count))
        })
        .collect()
}

/// The groups one record makes: none with a count of 0, else x * y * z.
fn groups(rec: [u32; 3], count: Option<u32>) -> u64 {
    if count == Some(0) {
        return 0;
    }
    rec.iter().map(|&v| u64::from(v)).product()
}

#[cfg(test)]
mod tests {
    /// A row still holding the fill is not read as a record of no groups: it waits for the GPU.
    #[test]
    fn an_unwritten_row_is_not_read_as_no_groups() {
        use super::{Row, UNWRITTEN, WORDS, read_rows};
        let row = |rec_skip, count_skip| Row { hash: String::new(), state: "ran", rec_skip, count_skip };
        let rows = [row(1, None), row(0, Some(2)), row(0, Some(0))];
        let mut words = vec![UNWRITTEN; WORDS * 3];
        // Row 0: record at dword 1 (16, 2, 1), no count.
        words[1..4].copy_from_slice(&[16, 2, 1]);
        // Row 1: record (4, 4, 1), count still unwritten.
        words[WORDS..WORDS + 3].copy_from_slice(&[4, 4, 1]);
        // Row 2: record (0, 1, 1) and a count of 3, copied.
        words[2 * WORDS..2 * WORDS + 3].copy_from_slice(&[0, 1, 1]);
        words[2 * WORDS + 8] = 3;
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(read_rows(&rows, &raw), [Some(32), None, Some(0)]);
    }

    #[test]
    fn a_record_makes_its_groups_unless_its_count_is_zero() {
        assert_eq!(super::groups([16, 2, 1], None), 32);
        assert_eq!(super::groups([16, 2, 1], Some(3)), 32);
        assert_eq!(super::groups([16, 2, 1], Some(0)), 0);
        assert_eq!(super::groups([0, 1, 1], None), 0);
    }
}
