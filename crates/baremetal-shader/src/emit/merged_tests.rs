//! `Options::merged_draws`: the search a merged mesh program makes for its
//! draw (`Lower::merged_draw`), mirrored here step for step, and the
//! translation of a merged pair's parts.

use super::{DRAW_SEMANTIC, DRAW_TABLE, Options};
use crate::dxbc::{Container, FourCC};
use crate::native::synthetic;

/// The draw a merged mesh program's thread group `group` belongs to, as its
/// translation finds it: from `starts` (each draw's first group, then the
/// grid's end), the last draw whose first group is at or before `group`.
fn search(starts: &[u32], group: u32) -> u32 {
    let draws = (starts.len() - 1) as u32;
    let mut draw = 0u32;
    for k in (0..7).rev() {
        let at = draw + (1 << k);
        let fits = at < draws;
        let clamped = if fits { at } else { draws };
        let start = starts[clamped as usize];
        if fits && start <= group {
            draw = at;
        }
    }
    draw
}

/// Each draw's first group and the grid's end, from the draws' groups.
fn starts(groups: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(groups.len() + 1);
    let mut total = 0;
    for &g in groups {
        out.push(total);
        total += g;
    }
    out.push(total);
    out
}

#[test]
fn a_group_finds_its_draw_past_draws_of_no_groups() {
    // Draws 0, 1, 3 and 5 are culled (no groups): groups 0-2 are draw 2's,
    // 3-4 draw 4's.
    let s = starts(&[0, 0, 3, 0, 2, 0]);
    assert_eq!(s, vec![0, 0, 0, 3, 3, 5, 5]);
    let found: Vec<u32> = (0..5).map(|g| search(&s, g)).collect();
    assert_eq!(found, vec![2, 2, 2, 4, 4]);
}

#[test]
fn every_group_of_a_long_run_finds_its_draw() {
    let groups: Vec<u32> = (0..128).map(|i| [1, 0, 3, 2, 0, 7][i % 6]).collect();
    let s = starts(&groups);
    for (d, &g) in groups.iter().enumerate() {
        for local in 0..g {
            assert_eq!(
                search(&s, s[d] + local),
                d as u32,
                "group {local} of draw {d}"
            );
        }
    }
}

#[test]
fn a_merged_mesh_and_pixel_pair_translates_and_parses() {
    let (ms, ps) = synthetic::grid_pair(4, false, 64);
    let options = Options {
        merged_draws: true,
        wave32_host: true,
        zero_copy_memory: true,
        ..Default::default()
    };
    let (mesh, pixel) = super::translate_linked(&ms, Some(&ps), options).unwrap();
    let pixel = pixel.expect("pixel");
    assert!(
        mesh.root_srvs.contains(&DRAW_TABLE),
        "merged mesh binds the draw table: {:?}",
        mesh.root_srvs
    );
    let mesh_c = Container::parse(&mesh.dxil).expect("mesh DXIL container");
    let pixel_c = Container::parse(&pixel.dxil).expect("pixel DXIL container");
    assert!(mesh_c.part(FourCC::DXIL).is_some());
    assert!(pixel_c.part(FourCC::DXIL).is_some());
    let prims = super::signature(mesh_c.part(FourCC::PSG1).expect("PSG1").data).expect("prims");
    assert!(
        prims.iter().any(|e| e.name == DRAW_SEMANTIC),
        "merged mesh passes {DRAW_SEMANTIC}: {prims:?}"
    );
    // Off by default: the same pair without the switch keeps ordinary bindings.
    let (plain, _) = super::translate_linked(
        &ms,
        Some(&ps),
        Options {
            wave32_host: true,
            zero_copy_memory: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!plain.root_srvs.contains(&DRAW_TABLE));
}
