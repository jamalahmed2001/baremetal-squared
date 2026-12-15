//! Tests of `BAREMETAL_TRACE_BVH_COPIES` (#496): the copy shape, the classification and the
//! structure map.

use super::*;

#[test]
fn only_a_source_view_and_a_destination_view_is_the_copy_shape() {
    assert!(is_copy_shape(&[(0, View::Srv), (1, View::Uav)]));
    assert!(is_copy_shape(&[(1, View::Uav), (0, View::Srv)]));
    // The builder's update pass has one of each, in other parameters.
    assert!(!is_copy_shape(&[(4, View::Uav), (5, View::Srv)]));
    assert!(!is_copy_shape(&[(0, View::Uav), (1, View::Uav)]));
    assert!(!is_copy_shape(&[
        (0, View::Srv),
        (1, View::Uav),
        (2, View::Uav)
    ]));
    assert!(!is_copy_shape(&[(0, View::Srv)]));
    assert!(!is_copy_shape(&[]));
}

#[test]
fn a_copy_moves_dword_1_times_64_plus_a_header() {
    assert_eq!(header_size(0), 64);
    assert_eq!(header_size(45), 45 * 64 + 64);
    assert_eq!(header_size(u32::MAX), u64::from(u32::MAX) * 64 + 64);
}

#[test]
fn the_size_bound_flags_a_copy_larger_than_the_reported_size() {
    assert!(!past_reported(0x1000, None));
    assert!(!past_reported(0x1000, Some(0x1000)));
    assert!(!past_reported(0x0fc0, Some(0x1000)));
    assert!(past_reported(0x1040, Some(0x1000)));
    // A stale report of a smaller structure: the copy runs past the destination.
    assert!(past_reported(header_size(200), Some(header_size(3))));
}

#[test]
fn ranges_meet_only_when_they_share_a_byte() {
    assert!(ranges_overlap(0x1000, 0x100, 0x10ff, 0x10));
    assert!(!ranges_overlap(0x1000, 0x100, 0x1100, 0x10));
    assert!(!ranges_overlap(0x1100, 0x10, 0x1000, 0x100));
    assert!(ranges_overlap(0x1000, 0x1000, 0x1400, 0x10));
    assert!(!ranges_overlap(0x1000, 0, 0x1000, 0x10));
    assert!(!ranges_overlap(u64::MAX - 4, 0x100, 0, 0x10));
}

#[test]
fn heads_tell_a_copy_from_a_reported_size() {
    let (a, b) = (0xa71d_0fd00, 0xa72c_1b000);
    assert_eq!(
        classify(a, b, &[0xaa, 5, 1, 2], &[0xaa, 5, 9, 9]),
        Some(Kind::Copy {
            size: header_size(5)
        })
    );
    assert_eq!(
        classify(a, b, &[0xaa, 5], &[0x1c0, 0]),
        Some(Kind::Info { reported: 0x1c0 })
    );
    assert_eq!(
        classify(a, 0xd2d_190108, &[0xaa, 5], &[0, 1]),
        Some(Kind::Info { reported: 1 << 32 })
    );
    // The same head at an unaligned destination is no structure copy either.
    assert_eq!(
        classify(a, b + 8, &[0xaa, 5], &[0xaa, 5]),
        Some(Kind::Info {
            reported: 5 << 32 | 0xaa
        })
    );
    assert_eq!(classify(a, b, &[0xaa], &[0xaa, 5]), None);
}

/// In the first world load (#496) the copy program ran in place, source and destination one
/// address, so every dispatch's destination "started with the source's header" and was taken
/// for a copy of `dword 1 * 64 + 64` bytes: 2 GiB for one header. Another program copied a
/// 16-byte record from an unaligned address, whose dword 1 is a float.
#[test]
fn in_place_runs_and_unaligned_records_are_not_copies() {
    assert_eq!(
        classify(
            0xa71d_5e500,
            0xa71d_5e500,
            &[0x8004_0006, 0x01f1_03e5],
            &[0x8004_0006, 0x01f1_03e5]
        ),
        Some(Kind::InPlace)
    );
    assert_eq!(
        classify(
            0xa6a5_4780c,
            0xd2d1_90100,
            &[0x20e, 0xfd7a_9a31],
            &[0x20e, 0xfd7a_9a31]
        ),
        Some(Kind::Record)
    );
}

fn at(size: u64, head: [u32; 2], frame: u64) -> Structure {
    Structure { size, head, frame }
}

#[test]
fn a_copy_that_runs_into_the_next_structure_meets_it() {
    let mut s = Structures::default();
    s.note(0x1000, at(0x400, [1, 15], 1));
    s.note(0x1400, at(0x200, [2, 7], 1));
    let intact = |a: u64| Some(if a == 0x1000 { [1, 15] } else { [2, 7] });
    // Within its own room: nothing met.
    assert!(s.meets(0x1000, 0x400, intact).is_empty());
    // A copy of 0x500 bytes to 0x1000 runs 0x100 into the structure at 0x1400.
    let met = s.meets(0x1000, 0x500, intact);
    assert_eq!(
        met,
        [Met {
            at: 0x1400,
            structure: at(0x200, [2, 7], 1),
            intact: true
        }]
    );
    // A copy to 0xf00 runs into the structure at 0x1000 and stops short of the next.
    let met: Vec<u64> = s.meets(0xf00, 0x200, intact).iter().map(|m| m.at).collect();
    assert_eq!(met, [0x1000]);
    // Ending exactly where the next one starts meets nothing.
    assert!(s.meets(0x1600, 0x100, intact).is_empty());
}

#[test]
fn a_structure_whose_header_changed_is_reported_once_and_forgotten() {
    let mut s = Structures::default();
    s.note(0x2000, at(0x100, [3, 3], 4));
    let changed = |_: u64| Some([0x4228_0000, 0xc3a4_4000]);
    let met = s.meets(0x1f80, 0x100, changed);
    assert_eq!(met.len(), 1);
    assert!(!met[0].intact);
    assert_eq!(s.len(), 0);
    assert!(s.meets(0x1f80, 0x100, changed).is_empty());
    // Unreadable counts as changed.
    s.note(0x2000, at(0x100, [3, 3], 4));
    assert!(!s.meets(0x1f80, 0x100, |_| None)[0].intact);
}

#[test]
fn seeing_a_structure_again_refreshes_it_and_empty_ones_are_not_kept() {
    let mut s = Structures::default();
    s.note(0x3000, at(0x100, [1, 3], 1));
    s.note(0x3000, at(0x200, [1, 7], 9));
    s.note(0, at(0x100, [1, 3], 1));
    s.note(0x5000, at(0, [0, 0], 1));
    assert_eq!(s.len(), 1);
    let met = s.meets(0x3100, 0x10, |_| Some([1, 7]));
    assert_eq!(
        met,
        [Met {
            at: 0x3000,
            structure: at(0x200, [1, 7], 9),
            intact: true
        }]
    );
}
