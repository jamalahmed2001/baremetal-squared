//! Coalescing and submission-time partitioning of deferred 4/8-byte bottom-of-pipe value writes.
//!
//! `NativeList::write_value` records 4- and 8-byte breadcrumb writes in `NativeList::value_writes`
//! instead of emitting per-byte `Cmd::Fill` commands mid-list (which would split compute/render
//! encoders into extra blit passes). At submission time, writes that do not overlap any later
//! list's `Copy`/`Fill` commands are coalesced into a single run-length-encoded trailing fill
//! batch; any list whose value writes overlap a subsequent list's copy/fill materializes
//! immediately after that list in submission order.

use baremetal_backend::resources::GraphicsBackend;

use super::list::{Cmd, NativeList};

/// Coalesces bottom-of-pipe 4/8-byte `value_writes` into run-length-encoded `Cmd::Fill` commands.
pub(super) fn materialize_value_write_entries<B: GraphicsBackend>(
    writes: impl IntoIterator<Item = (u64, u8, u64)>,
) -> Vec<Cmd<B>> {
    let mut coalesced: Vec<(u64, u8, u64)> = Vec::new();
    for (at, bytes, value) in writes {
        let end = at.saturating_add(u64::from(bytes));
        let mut partial = false;
        for &(pa, pb, _) in &coalesced {
            let pend = pa.saturating_add(u64::from(pb));
            if (pa != at || pb != bytes) && pa < end && at < pend {
                partial = true;
                break;
            }
        }
        if !partial
            && let Some(slot) = coalesced.iter_mut().find(|w| w.0 == at && w.1 == bytes)
        {
            slot.2 = value;
        } else {
            coalesced.push((at, bytes, value));
        }
    }
    let mut out = Vec::with_capacity(coalesced.len() * 2);
    for (at, bytes, value) in coalesced {
        let le = value.to_le_bytes();
        let slice = &le[..usize::from(bytes)];
        let mut i = 0;
        while i < slice.len() {
            let b = slice[i];
            let mut j = i + 1;
            while j < slice.len() && slice[j] == b {
                j += 1;
            }
            out.push(Cmd::Fill {
                dst: at + i as u64,
                len: j - i,
                value: b,
            });
            i = j;
        }
    }
    out
}

/// Coalesces bottom-of-pipe 4/8-byte `value_writes` across a submission's lists into
/// run-length-encoded trailing `Cmd::Fill` commands emitted once at the end of the submission.
pub(super) fn materialize_value_writes<B: GraphicsBackend>(
    lists: &[&NativeList<B>],
) -> Vec<Cmd<B>> {
    let total: usize = lists.iter().map(|l| l.value_writes.len()).sum();
    if total == 0 {
        return Vec::new();
    }
    materialize_value_write_entries(lists.iter().flat_map(|l| l.value_writes.iter().copied()))
}

/// Returns `true` when `cmd` accesses (reads or writes) any byte in `addr..addr+len`.
fn cmd_overlaps_range<B: GraphicsBackend>(cmd: &Cmd<B>, addr: u64, len: u64) -> bool {
    let end = addr.saturating_add(len);
    let hit = |a: u64, l: usize| l > 0 && a < end && addr < a.saturating_add(l as u64);
    match *cmd {
        Cmd::Fill { dst, len, .. } => hit(dst, len),
        Cmd::Copy { dst, src, len } => hit(dst, len) || hit(src, len),
        Cmd::CopyBufferToTexture { src, len, .. } => hit(src, len),
        Cmd::CopyTextureToBuffer { dst, len, .. } => hit(dst, len),
        _ => false,
    }
}

/// Partitions `lists`'s deferred `value_writes` into:
/// - `per_list[li]`: fills that must run immediately after `lists[li]` because a later list in the
///   same submission reads or writes an overlapping address via `Copy`/`Fill`, and
/// - `trailing`: all remaining `value_writes` coalesced once at the end of the submission.
pub(super) fn partition_value_writes<B: GraphicsBackend>(
    lists: &[&NativeList<B>],
) -> (Vec<Vec<Cmd<B>>>, Vec<Cmd<B>>) {
    let total: usize = lists.iter().map(|l| l.value_writes.len()).sum();
    if total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut per_list: Vec<Vec<Cmd<B>>> = Vec::new();
    let mut trailing_entries: Vec<(u64, u8, u64)> = Vec::with_capacity(total.min(16));
    for (li, list) in lists.iter().enumerate() {
        if list.value_writes.is_empty() {
            continue;
        }
        let later_overlaps = lists[li + 1..].iter().any(|later| {
            later.cmds.iter().any(|c| {
                list.value_writes
                    .iter()
                    .any(|&(at, bytes, _)| cmd_overlaps_range(c, at, u64::from(bytes)))
            })
        });
        if later_overlaps {
            if per_list.is_empty() {
                per_list.resize_with(lists.len(), Vec::new);
            }
            per_list[li] = materialize_value_write_entries(list.value_writes.iter().copied());
        } else {
            trailing_entries.extend_from_slice(&list.value_writes);
        }
    }
    let trailing = if trailing_entries.is_empty() {
        Vec::new()
    } else {
        materialize_value_write_entries(trailing_entries)
    };
    (per_list, trailing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;

    #[test]
    fn write_value_defers_and_coalesces_repeated_breadcrumbs_without_splitting_cmds() {
        let mut l = NativeList::<Recording>::default();
        l.write_value(0x1000, 1, 4);
        l.write_value(0x1000, 2, 4);
        l.write_value(0x1000, 0x0000_0005, 4);
        l.write_value(0x2000, 0, 8);
        assert!(l.cmds.is_empty(), "4/8-byte value writes must not split mid-list cmds");
        assert!(!l.is_empty(), "list with only value_writes is not empty");
        let fills = materialize_value_writes(&[&l]);
        // 0x1000 -> [0x05] + [0x00; 3], 0x2000 -> [0x00; 8] = 3 coalesced fills instead of 20.
        assert_eq!(fills.len(), 3);
        assert!(matches!(fills[0], Cmd::Fill { dst: 0x1000, len: 1, value: 5 }));
        assert!(matches!(fills[1], Cmd::Fill { dst: 0x1001, len: 3, value: 0 }));
        assert!(matches!(fills[2], Cmd::Fill { dst: 0x2000, len: 8, value: 0 }));

        // An overlapping fill or copy after write_value must flush the prior write_value in order
        // rather than letting trailing coalescing overwrite the later fill/copy.
        let mut ordered = NativeList::<Recording>::default();
        ordered.write_value(0x3000, 0x1122_3344, 4);
        ordered.fill(0x3000, 4, 0x99);
        assert!(ordered.value_writes.is_empty());
        assert_eq!(ordered.cmds.len(), 5);
        assert!(matches!(ordered.cmds[4], Cmd::Fill { dst: 0x3000, len: 4, value: 0x99 }));

        ordered.write_value(0x4000, 7, 4);
        ordered.copy_buffer_region(0x5000, 0x4000, 4);
        assert!(ordered.value_writes.is_empty());
        assert!(matches!(
            ordered.cmds.last(),
            Some(Cmd::Copy { dst: 0x5000, src: 0x4000, len: 4 })
        ));
    }

    #[test]
    fn partition_flushes_overlapping_list_in_order_and_coalesces_disjoint_lists() {
        let mut l0 = NativeList::<Recording>::default();
        l0.write_value(0x1000, 0x0000_000A, 4);
        let mut l1 = NativeList::<Recording>::default();
        l1.copy_buffer_region(0x2000, 0x1000, 4);
        l1.write_value(0x3000, 1, 4);
        let mut l2 = NativeList::<Recording>::default();
        l2.write_value(0x3000, 2, 4);

        let (per_list, trailing) = partition_value_writes(&[&l0, &l1, &l2]);
        assert_eq!(per_list.len(), 3);
        assert!(!per_list[0].is_empty(), "l0 overlaps l1 copy and must flush after l0");
        assert!(per_list[1].is_empty());
        assert!(per_list[2].is_empty());
        // l1 and l2 both write 0x3000 with no later overlapping copy/fill -> coalesced to value 2.
        assert_eq!(trailing.len(), 2);
        assert!(matches!(trailing[0], Cmd::Fill { dst: 0x3000, len: 1, value: 2 }));
        assert!(matches!(trailing[1], Cmd::Fill { dst: 0x3001, len: 3, value: 0 }));
    }
}
