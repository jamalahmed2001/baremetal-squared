use super::{dropped_levels, host_mip_range};

#[test]
fn only_large_sampled_2d_textures_with_a_lower_level_lose_their_top() {
    assert_eq!(dropped_levels(1, false, false, 11, 2048), 1);
    assert_eq!(dropped_levels(1, false, false, 2, 1024), 1);
    assert_eq!(
        dropped_levels(0, false, false, 11, 2048),
        0,
        "off unless asked for"
    );
    assert_eq!(
        dropped_levels(1, true, false, 11, 2048),
        0,
        "render targets and UAVs keep it"
    );
    assert_eq!(
        dropped_levels(1, false, true, 11, 2048),
        0,
        "3D textures keep it"
    );
    assert_eq!(
        dropped_levels(1, false, false, 1, 4096),
        0,
        "no lower level to fall back on"
    );
    assert_eq!(
        dropped_levels(1, false, false, 10, 1023),
        0,
        "small textures keep it"
    );
    assert_eq!(
        dropped_levels(1, false, false, 13, 8192),
        1,
        "setting 1 never drops two"
    );
}

#[test]
fn setting_two_drops_a_second_level_only_from_very_large_textures() {
    assert_eq!(dropped_levels(2, false, false, 13, 4096), 2);
    assert_eq!(dropped_levels(2, false, false, 13, 8192), 2);
    assert_eq!(
        dropped_levels(2, false, false, 12, 2048),
        1,
        "large, not very large: one"
    );
    assert_eq!(
        dropped_levels(2, false, false, 2, 4096),
        1,
        "keeps at least one level"
    );
    assert_eq!(
        dropped_levels(2, false, false, 3, 4096),
        2,
        "two levels below the top: both may go"
    );
    assert_eq!(
        dropped_levels(2, true, false, 13, 4096),
        0,
        "GPU-written textures keep everything"
    );
}

#[test]
fn views_map_title_levels_onto_the_host_texture() {
    // Nothing dropped: unchanged.
    assert_eq!(host_mip_range(2, 3, 0, 0), (2, 3));
    // Whole chain (11 title levels, 10 on the host).
    assert_eq!(host_mip_range(0, 11, 1, 10), (0, 10));
    // A view of the dropped top level alone sees the host's top.
    assert_eq!(host_mip_range(0, 1, 1, 10), (0, 1));
    // Lower levels keep their content, one index down.
    assert_eq!(host_mip_range(3, 2, 1, 10), (2, 2));
    // A count past the end is clamped to the host's levels.
    assert_eq!(host_mip_range(5, 99, 1, 10), (4, 6));
    // Two dropped (13 title levels, 11 on the host): views of either dropped level see the
    // host's top; lower levels move two down.
    assert_eq!(host_mip_range(0, 13, 2, 11), (0, 11));
    assert_eq!(host_mip_range(1, 1, 2, 11), (0, 1));
    assert_eq!(host_mip_range(4, 3, 2, 11), (2, 3));
}
