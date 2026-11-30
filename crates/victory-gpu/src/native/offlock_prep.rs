//! `VICTORY_OFFLOCK_PREP`: snapshot under TITLE, yield for classify/decode/args on
//! `parallel_encode` workers, re-take and apply. Default **on** on macOS (`=0` opt-out).
//! `reports/offlock-prep.md`, `reports/arch-host-model.md`.

use std::sync::OnceLock;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_OFFLOCK_PREP") {
        Ok(v) if v.trim() == "0" => false,
        Ok(_) => true,
        Err(_) => cfg!(target_os = "macos"),
    })
}

#[cfg(target_os = "macos")]
pub(crate) fn workers() -> usize {
    victory_metal::parallel_encode::workers()
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn workers() -> usize {
    1
}

#[derive(Clone, Debug)]
pub(crate) struct TableSnap {
    pub records: Vec<[u8; 12]>,
    pub clean: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlannedEntry {
    pub rel: usize,
    /// 0 = needs mirror, 1 = zero record (nothing path).
    pub kind: u8,
}

pub(crate) fn classify_table(snap: &TableSnap) -> Vec<PlannedEntry> {
    let mut out = Vec::new();
    let mut clean_i = 0usize;
    for rel in 0..snap.records.len() {
        while clean_i < snap.clean.len() && snap.clean[clean_i] < rel {
            clean_i += 1;
        }
        if clean_i < snap.clean.len() && snap.clean[clean_i] == rel {
            continue;
        }
        let kind = if snap.records[rel] == [0; 12] { 1 } else { 0 };
        out.push(PlannedEntry { rel, kind });
    }
    out
}

pub(crate) fn classify_tables(snaps: &[TableSnap], threads: usize) -> Vec<Vec<PlannedEntry>> {
    super::parallel_host::map_collect(snaps.len(), threads, |i| classify_table(&snaps[i]))
}

/// Pack translated-args constant dwords offlock (no Metal / pairs). View slots stay on apply.
pub(crate) fn pack_user_dwords(
    user_data: &[victory_shader::emit::UserData],
    dwords: usize,
    threads: [u32; 3],
    roots: &[(u8, RootSnap)],
) -> Result<Vec<u32>, String> {
    use victory_shader::emit::DISPATCH_THREADS;
    use victory_shader::RootType;
    let mut values = vec![0u32; dwords];
    for u in user_data {
        if u.slot == DISPATCH_THREADS {
            values[u.index as usize] = threads.get(u.dword as usize).copied().unwrap_or(u32::MAX);
            continue;
        }
        let root = roots
            .iter()
            .find(|(slot, _)| *slot == u.slot)
            .map(|(_, r)| r)
            .ok_or_else(|| format!("root parameter {} never set", u.slot))?;
        values[u.index as usize] = match (u.root, root) {
            (RootType::Constants, RootSnap::Constants(c)) => {
                c.get(u.dword as usize).copied().unwrap_or(0)
            }
            (RootType::Table, RootSnap::Table { byte_offset, .. }) => *byte_offset,
            (RootType::Descriptor, RootSnap::View(a)) if u.dword < 2 => {
                (a >> (32 * u.dword)) as u32
            }
            // View-pair / stride slots need live host — mark so apply fills them.
            (RootType::Descriptor, RootSnap::View(_)) => u32::MAX,
            (kind, _) => {
                return Err(format!(
                    "root parameter {} is not what the shader reads it as ({kind:?}, dword {})",
                    u.slot, u.dword
                ));
            }
        };
    }
    Ok(values)
}

#[derive(Clone, Debug)]
pub(crate) enum RootSnap {
    Constants(Vec<u32>),
    Table { byte_offset: u32 },
    View(u64),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_skips_clean_and_marks_zero() {
        let snap = TableSnap {
            records: vec![[0; 12], [1; 12], [2; 12], [0; 12]],
            clean: vec![1],
        };
        let got = classify_table(&snap);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].rel, 0);
        assert_eq!(got[0].kind, 1);
        assert_eq!(got[1].rel, 2);
        assert_eq!(got[1].kind, 0);
        assert_eq!(got[2].rel, 3);
        assert_eq!(got[2].kind, 1);
    }

    #[test]
    fn classify_tables_ordered() {
        let snaps = vec![
            TableSnap {
                records: vec![[1; 12]],
                clean: vec![],
            },
            TableSnap {
                records: vec![[0; 12]],
                clean: vec![],
            },
        ];
        let got = classify_tables(&snaps, 2);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0][0].kind, 0);
        assert_eq!(got[1][0].kind, 1);
    }

    #[test]
    fn pack_user_dwords_constants_and_table() {
        use victory_shader::emit::UserData;
        use victory_shader::RootType;
        let user = vec![
            UserData {
                slot: 0,
                index: 0,
                dword: 0,
                root: RootType::Constants,
            },
            UserData {
                slot: 1,
                index: 1,
                dword: 0,
                root: RootType::Table,
            },
        ];
        let roots = vec![
            (0, RootSnap::Constants(vec![42])),
            (1, RootSnap::Table { byte_offset: 96 }),
        ];
        let v = pack_user_dwords(&user, 2, [1, 1, 1], &roots).unwrap();
        assert_eq!(v, vec![42, 96]);
    }
}
