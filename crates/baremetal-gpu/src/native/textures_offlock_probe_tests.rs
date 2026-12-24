use super::*;
use crate::native::host::mirror_tests::Recording;
use baremetal_formats::texture::{Desc, Swizzle};

fn tracked(memory: &[u8], key: usize) -> Tracked<Recording> {
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    Tracked {
        #[cfg(target_os = "macos")]
        write_watch: Default::default(),
        texture: Rc::new(key),
        info: TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            flags: 0,
            layout,
            memory: memory.as_ptr(),
            size: memory.len(),
        },
        serial: key as u64 + 1,
        last: Some(crate::native::content_hash::hash(memory)),
        parts: Default::default(),
        uploads: 2,
        uploaded_mips: 1,
        hot_until: 100,
        probe: Some(crate::native::content_hash::hash(memory)),
        sampled_sees_writes: false,
        partial_rewrites: 0,
        unchanged_whole: 0,
        skipped: 0,
        partial: false,
        blank: false,
        #[cfg(target_os = "macos")]
        target_views: Vec::new(),
        gpu_written: false,
        barrier_owned: false,
        used: 0,
        dropped: 0,
        host_bytes: 0,
        pool_origin: None,
        last_named_epoch: 0,
    }
}

pub(super) fn fixture(memory: &[u8], count: usize) -> Title<Recording> {
    // shortcut: resets the process-wide watch, so these tests must not run in parallel
    // (`.cargo/config.toml` runs tests serially, #92); give them their own `Watched` to lift it.
    watch(|w| *w = Watch::default());
    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    for key in 0..count {
        t.textures.insert(key, tracked(memory, key));
    }
    t.hot_keys = (0..count).collect();
    t
}

/// #229: at the end of its hot window a glyph cache stays hot and its unchanged whole probe
/// schedules no upload job, whereas a changed whole probe marks it dirty at once and a texture
/// written whole cools and is left to the scanner.
#[test]
fn a_glyph_cache_stays_hot_after_its_window() {
    let memory = [0x42; 256];
    let (mut dirty, mut whole, mut spare) = (FastSet::default(), 0, 0);
    let mut glyphs = tracked(&memory, 1);
    glyphs.partial_rewrites = GLYPH_CACHE_REWRITES;
    let end = glyphs.hot_until;
    let unchanged = ProbeSample::Whole(glyphs.last.unwrap());
    assert!(!apply_probe(
        &mut glyphs,
        1,
        Some(end),
        unchanged,
        false,
        &mut dirty,
        &mut whole,
        &mut spare
    ));
    assert_eq!(glyphs.hot_until, end + u64::from(HOT));
    assert!(
        dirty.is_empty(),
        "unchanged whole probe schedules no upload job"
    );

    let changed = ProbeSample::Whole(crate::native::content_hash::hash(&[0x99; 256]));
    assert!(!apply_probe(
        &mut glyphs,
        1,
        Some(end),
        changed,
        false,
        &mut dirty,
        &mut whole,
        &mut spare
    ));
    assert!(
        dirty.contains(&1),
        "changed whole probe marks the glyph cache dirty at once"
    );

    let mut streamed = tracked(&memory, 2);
    streamed.partial_rewrites = GLYPH_CACHE_REWRITES - 1;
    let unchanged = ProbeSample::Hot(streamed.probe.unwrap());
    assert!(apply_probe(
        &mut streamed,
        2,
        Some(end),
        unchanged,
        false,
        &mut dirty,
        &mut whole,
        &mut spare
    ));
    assert_eq!(streamed.hot_until, 0);

    // A mip-streamed texture (`mips > 1`) whose streamed mips happened to miss the sampled
    // windows twice must still cool rather than stay hot forever as a glyph cache.
    let mut mipmapped = tracked(&memory, 3);
    mipmapped.info.layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth: 1,
        mips: 2,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    mipmapped.partial_rewrites = GLYPH_CACHE_REWRITES;
    let unchanged = ProbeSample::Hot(mipmapped.probe.unwrap());
    assert!(apply_probe(
        &mut mipmapped,
        3,
        Some(end),
        unchanged,
        false,
        &mut dirty,
        &mut whole,
        &mut spare
    ));
    assert_eq!(mipmapped.hot_until, 0);
}

/// With `BAREMETAL_PLACED_AGAIN=1`, a texture placed again before its first write is still
/// probed until that write; a cold one gets the usual window.
#[test]
fn a_texture_placed_again_before_its_first_write_is_probed_until_it() {
    let memory = [0x42; 256];
    let mut t = fixture(&memory, 2);
    t.reread_placed = true;
    t.sync_serial = 7;
    (
        t.textures.get_mut(&0).unwrap().hot_until,
        t.textures.get_mut(&0).unwrap().uploads,
    ) = (u64::MAX, 1);
    t.textures.get_mut(&1).unwrap().hot_until = 0;
    t.hot_keys = vec![0];
    t.placed_again(0);
    t.placed_again(1);
    assert_eq!(t.textures[&0].hot_until, u64::MAX, "until its first write");
    assert_eq!(t.textures[&1].hot_until, 7 + u64::from(HOT));
    assert_eq!(t.hot_keys, [0, 1], "each is in the list once");
}

/// #229: `glyph_keys` probes whole at most once per non-zero frame, rotates `glyph_cursor`
/// across `GLYPH_PROBE_BUDGET`, and does not steal `PROBE_BUDGET` from `hot_keys`/`blank_keys`.
#[test]
fn glyph_probes_run_once_per_frame_rotate_cursor_and_leave_round_budgets_intact() {
    let atlas_mem = vec![0x42u8; PROBE_WHOLE];
    let hot_mem = [0x11u8; 256];
    let mut t = fixture(&hot_mem, MIN_SYNC_HOT * 2);
    // Five 4 MiB alpha atlases (20 MiB > `GLYPH_PROBE_BUDGET` = 16 MiB): four fit per frame,
    // so `glyph_cursor` must rotate so all five are visited across two frames.
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 2048,
        height: 2048,
        depth: 1,
        mips: 1,
        element_bytes: 1,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let hash = crate::native::content_hash::hash(&atlas_mem);
    let atlas_keys: Vec<usize> = (1000..1005).collect();
    for &key in &atlas_keys {
        let mut tr = tracked(&hot_mem, key);
        tr.info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 65,
            width: 2048,
            height: 2048,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: atlas_mem.as_ptr(),
            size: PROBE_WHOLE,
        };
        tr.last = Some(hash);
        tr.probe = Some(hash);
        t.textures.insert(key, tr);
        t.hot_keys.push(key);
        t.glyph_keys.push(key);
    }

    // Frame 20, submission 1: probes 4 atlases (`16 MiB`) and leaves `rounds[0]` with its own
    // `PROBE_BUDGET`.
    let (_, f20_sub1) = t.probe_jobs_for_frame(20);
    let first_visited: Vec<usize> = f20_sub1.glyphs.iter().map(|j| j.key).collect();
    assert_eq!(first_visited, vec![1000, 1001, 1002, 1003]);
    assert_eq!(f20_sub1.budget, PROBE_BUDGET);
    t.apply_probes(read_probes(f20_sub1));
    assert_eq!(t.glyph_cursor, 4);

    // Frame 20, submission 2: skipped for `glyphs` (already probed in frame 20).
    let (_, f20_sub2) = t.probe_jobs_for_frame(20);
    assert!(
        f20_sub2.glyphs.is_empty(),
        "glyph caches are probed whole at most once per frame"
    );
    t.apply_probes(read_probes(f20_sub2));
    assert_eq!(
        t.glyph_cursor, 4,
        "an empty glyph round keeps `glyph_cursor` where it left off"
    );

    // Frame 21, submission 1: resumes from `glyph_cursor == 4`, visiting `1004` first.
    let (_, f21_sub1) = t.probe_jobs_for_frame(21);
    let second_visited: Vec<usize> = f21_sub1.glyphs.iter().map(|j| j.key).collect();
    assert_eq!(second_visited, vec![1004, 1000, 1001, 1002]);
    t.apply_probes(read_probes(f21_sub1));
    assert_eq!(t.glyph_cursor, 3);
}

/// #148: `probe_jobs` takes the process-wide `WATCH.dirty` set, which an earlier test's
/// scanner marks (or its own writes) can leave holding keys the next fixture reuses.
#[test]
fn a_dirty_mark_left_by_an_earlier_test_does_not_reach_the_next_fixture() {
    watch(|w| w.dirty.extend([0, 3]));
    let memory = [0x42; 256];
    let (initial, _) = fixture(&memory, 4).probe_jobs();
    assert!(initial.is_empty());
}

#[test]
fn offlock_probes_match_locked_policy_and_reject_stale_results() {
    fn sendable<T: Send>() {}
    sendable::<ProbeJobs>();
    sendable::<ProbeResults>();
    let memory = [0x42; 256];
    let mut locked = fixture(&memory, 4);
    let mut unlocked = fixture(&memory, 4);
    let (initial, jobs) = unlocked.probe_jobs();
    assert!(initial.is_empty());
    let results = read_probes(jobs);
    let mut actual: Vec<_> = unlocked
        .apply_probes(results)
        .iter()
        .map(|j| j.key)
        .collect();
    let mut expected: Vec<_> = locked
        .sync_jobs_within(None)
        .iter()
        .map(|j| j.key)
        .collect();
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
    for key in 0..4 {
        assert_eq!(
            unlocked.textures[&key].skipped,
            locked.textures[&key].skipped
        );
        assert_eq!(
            unlocked.textures[&key].hot_until,
            locked.textures[&key].hot_until
        );
    }
    for change in 0..5 {
        let mut t = fixture(&memory, 1);
        let (_, jobs) = t.probe_jobs();
        let results = read_probes(jobs);
        match change {
            0 => {
                t.textures.remove(&0);
            }
            1 => t.textures.get_mut(&0).unwrap().serial += 1,
            2 => t.textures.get_mut(&0).unwrap().last = None,
            3 => t.textures.get_mut(&0).unwrap().uploads += 1,
            _ => t.textures.get_mut(&0).unwrap().gpu_written = true,
        }
        assert!(t.apply_probes(results).is_empty(), "stale result {change}");
    }
}

#[test]
fn offlock_probe_working_set_is_bounded_and_round_robin_does_not_starve() {
    let memory = [0x42; 256];
    let mut t = fixture(&memory, PROBE_JOBS + 7);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..100 {
        let (_, jobs) = t.probe_jobs();
        assert!(jobs.rounds[0].len() <= PROBE_JOBS);
        let results = read_probes(jobs);
        seen.extend(results.rounds[0].iter().map(|(j, _)| j.key));
        t.apply_probes(results);
        if seen.len() == PROBE_JOBS + 7 {
            break;
        }
    }
    assert_eq!(seen.len(), PROBE_JOBS + 7);
}

#[test]
fn blank_probe_and_expiration_keep_the_next_cursor_valid() {
    let memory = [0x42; 256];
    let mut t = fixture(&memory, 4);
    t.hot_cursor = 3;
    t.textures.get_mut(&1).unwrap().hot_until = 0;
    t.textures.get_mut(&2).unwrap().blank = true;
    t.blank_keys.push(2);
    let (_, jobs) = t.probe_jobs();
    assert!(!jobs.rounds[0].iter().any(|j| j.key == 1));
    let result = read_probes(jobs);
    let keys: Vec<_> = t.apply_probes(result).into_iter().map(|j| j.key).collect();
    assert!(keys.contains(&2));
    assert!(!t.textures[&2].blank);
    assert!(t.blank_keys.is_empty());
    assert!(t.hot_cursor < t.hot_keys.len());
    assert_eq!(t.blank_cursor, 0);
}

/// One submission's texture sync as `glue::submit` makes it on the default off-lock path: a
/// round of probes if [`Title::take_probe_round`] gives one, else only the known-dirty sync.
/// The keys of the textures it would upload.
fn submission_sync(t: &mut Title<Recording>, frame: u64) -> Vec<usize> {
    if !t.take_probe_round(frame) {
        return t.dirty_jobs().into_iter().map(|j| j.key).collect();
    }
    let (initial, snapshot) = t.probe_jobs_for_frame(frame);
    let mut keys: Vec<usize> = initial.into_iter().map(|j| j.key).collect();
    keys.extend(
        t.apply_probes(read_probes(snapshot))
            .into_iter()
            .map(|j| j.key),
    );
    keys
}

/// `BAREMETAL_PROBE_ONCE_A_FRAME=1` (from the Halfwave Metal fork): a frame's first submission
/// probes, its later submissions do not, the next frame's first submission finds the write
/// they left; before the first frame wait (frame 0) and with the switch off, every submission
/// probes.
#[test]
fn probes_once_a_frame_take_one_round_per_frame() {
    let mut memory = vec![0x42u8; 256];
    let mut t = fixture(&memory, 1);
    let rewrite = |memory: &mut Vec<u8>, byte: u8| {
        // SAFETY: the tracked texture holds a raw pointer to `memory`; nothing reads it meanwhile.
        unsafe { std::ptr::write_bytes(memory.as_mut_ptr(), byte, memory.len()) };
    };

    // Off (the default): each submission of a frame takes a round and sees the write.
    {
        let _off = switch::force_off(switch::PROBE_ONCE_A_FRAME);
        assert!(t.take_probe_round(3));
        assert!(t.take_probe_round(3), "off: every submission takes a round");
        rewrite(&mut memory, 0x10);
        assert!(
            submission_sync(&mut t, 3).contains(&0),
            "off: found in the same frame"
        );
    }

    let _on = switch::force(switch::PROBE_ONCE_A_FRAME);
    // Frame 0 (before the first frame wait ends: loading): every submission probes.
    assert!(t.take_probe_round(0));
    assert!(t.take_probe_round(0));

    // Frame 5: the first submission probes and finds a write.
    rewrite(&mut memory, 0x20);
    assert!(
        submission_sync(&mut t, 5).contains(&0),
        "first submission of the frame probes"
    );
    // A later submission of frame 5 takes no round: a write since stays unseen.
    rewrite(&mut memory, 0x30);
    assert!(!t.take_probe_round(5), "one round a frame");
    assert!(
        !submission_sync(&mut t, 5).contains(&0),
        "later submissions of the frame do not probe"
    );
    // Frame 6's first submission finds it.
    assert!(
        submission_sync(&mut t, 6).contains(&0),
        "the next frame's first submission finds it"
    );
    assert!(!t.take_probe_round(6));
}

#[test]
fn probes_once_a_frame_keeps_per_submission_probes_while_movie_plane_is_hot() {
    let plane_mem = vec![0x42u8; 512 * 512];
    let mut t = fixture(&plane_mem, 1);
    let _on = switch::force(switch::PROBE_ONCE_A_FRAME);

    // Configure key 0 as a 512x512 single-mip R8_UNORM (256 KiB) movie Y plane that is hot.
    let plane_layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth: 1,
        mips: 1,
        element_bytes: 1,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    {
        let tr = t.textures.get_mut(&0).unwrap();
        tr.info.format = 61; // DXGI_FORMAT_R8_UNORM
        tr.info.width = 512;
        tr.info.height = 512;
        tr.info.layout = plane_layout;
        tr.info.size = plane_mem.len();
        tr.uploads = 4;
        tr.hot_until = t.sync_serial + u64::from(HOT) - 10;
    }

    assert!(t.has_active_movie_plane());
    assert!(t.take_probe_round(7));
    assert!(
        t.take_probe_round(7),
        "active movie plane must keep per-submission probes under PROBE_ONCE_A_FRAME"
    );

    // A one-shot streamed 1-mip R8 texture (`uploads < 4`) is NOT an active movie plane.
    t.textures.get_mut(&0).unwrap().uploads = 2;
    assert!(!t.has_active_movie_plane());
    t.textures.get_mut(&0).unwrap().uploads = 4;

    // A glyph cache (A8_UNORM = 65) of the same size is excluded.
    t.textures.get_mut(&0).unwrap().info.format = 65;
    assert!(!t.has_active_movie_plane());
    assert!(t.take_probe_round(8));
    assert!(!t.take_probe_round(8), "glyph cache must not force per-submission probes");

    // Once a movie plane has not been rewritten recently (> 64 submits ago), throttling resumes.
    {
        let tr = t.textures.get_mut(&0).unwrap();
        tr.info.format = 61;
        tr.hot_until = t.sync_serial + 10;
    }
    assert!(!t.has_active_movie_plane());
    assert!(t.take_probe_round(9));
    assert!(
        !t.take_probe_round(9),
        "stale movie plane (>64 submits since last rewrite) must resume PROBE_ONCE_A_FRAME"
    );

    // Static 1-mip textures awaiting their first rewrite (`hot_until == u64::MAX`) are NOT active movie planes.
    {
        let tr = t.textures.get_mut(&0).unwrap();
        tr.info.format = 61;
        tr.hot_until = u64::MAX;
    }
    assert!(!t.has_active_movie_plane());
    assert!(t.take_probe_round(10));
    assert!(
        !t.take_probe_round(10),
        "u64::MAX awaiting-first-write texture must not disable PROBE_ONCE_A_FRAME"
    );
}

#[test]
fn offlock_probe_per_frame_shares_one_budget_per_frame_and_caps_exhausted_rounds() {
    let hot_mem = [0x42; 256];
    let blank_mem = [0u8; 256];
    let count = MIN_SYNC_HOT * 4;
    let mut t = fixture(&hot_mem, count);
    for blank_id in 0..count {
        let key = count + blank_id;
        let mut tr = tracked(&blank_mem, key);
        tr.hot_until = 0;
        tr.blank = true;
        t.textures.insert(key, tr);
        t.blank_keys.push(key);
    }

    // Default (`BAREMETAL_PROBE_PER_FRAME` off): prior frame time does not throttle snapshots.
    let off = switch::force_off(switch::PROBE_PER_FRAME);
    t.probe_frame = (10, PROBE_BUDGET * 2);
    let (_, unthrottled) = t.probe_jobs_for_frame(10);
    assert_eq!(unthrottled.budget, PROBE_BUDGET);
    assert_eq!(unthrottled.rounds[0].len(), count);
    assert_eq!(unthrottled.rounds[1].len(), count);

    // Zero budget on `ProbeJobs` stops `read_probes` at `MIN_SYNC_HOT` even if more jobs exist.
    let zero_budget = ProbeJobs {
        budget: std::time::Duration::ZERO,
        ..unthrottled
    };
    let capped_read = read_probes(zero_budget);
    assert_eq!(capped_read.rounds[0].len(), MIN_SYNC_HOT);
    assert_eq!(capped_read.rounds[1].len(), MIN_SYNC_HOT);
    t.apply_probes(capped_read);
    drop(off);

    // `BAREMETAL_PROBE_PER_FRAME=1`: first submission of frame 11 gets full `PROBE_BUDGET`,
    // subsequent submissions after the frame's 2 * `PROBE_BUDGET` is spent snapshot and probe
    // only `MIN_SYNC_HOT` while advancing the round-robin cursor, and frame 12 restores the
    // full budget.
    let _guard = switch::force(switch::PROBE_PER_FRAME);
    let (_, first) = t.probe_jobs_for_frame(11);
    assert_eq!(first.frame, 11);
    assert_eq!(first.budget, PROBE_BUDGET);
    assert_eq!(first.rounds[0].len(), count);
    assert_eq!(first.rounds[1].len(), count);
    let mut first_res = read_probes(first);
    first_res.elapsed = [PROBE_BUDGET, PROBE_BUDGET];
    t.apply_probes(first_res);
    assert_eq!(t.probe_frame, (11, PROBE_BUDGET * 2));

    let cursor_before = (t.hot_cursor, t.blank_cursor);
    let (_, second) = t.probe_jobs_for_frame(11);
    assert!(second.budget.is_zero());
    assert_eq!(second.rounds[0].len(), MIN_SYNC_HOT);
    assert_eq!(second.rounds[1].len(), MIN_SYNC_HOT);
    let second_res = read_probes(second);
    assert_eq!(second_res.rounds[0].len(), MIN_SYNC_HOT);
    assert_eq!(second_res.rounds[1].len(), MIN_SYNC_HOT);
    t.apply_probes(second_res);
    assert_eq!(t.hot_cursor, (cursor_before.0 + MIN_SYNC_HOT) % count);
    assert_eq!(t.blank_cursor, (cursor_before.1 + MIN_SYNC_HOT) % count);

    let (_, next_frame) = t.probe_jobs_for_frame(12);
    assert_eq!(next_frame.frame, 12);
    assert_eq!(next_frame.budget, PROBE_BUDGET);
    assert_eq!(next_frame.rounds[0].len(), count);
    assert_eq!(next_frame.rounds[1].len(), count);
    assert_eq!(next_frame.rounds[0][0].key, t.hot_keys[t.hot_cursor]);
    assert_eq!(next_frame.rounds[1][0].key, t.blank_keys[t.blank_cursor]);
}

#[test]
fn mode_hot_write_hinted_uploads_1_queues_whole_read_when_samples_miss() {
    // Regression: under Mode::Hot, a newly streamed terrain/shoreline texture whose initial upload
    // read placeholder bytes (`uploads == 1`, `blank == false`) and then received a confirmed
    // `note_texture_write` hit outside the 8 sampled pages used to be dropped because `apply_probe`
    // gated whole-reads on `t.uploads >= 2`.
    let mem = vec![0xA5u8; 64 * 1024];
    let mut t = fixture(&mem, 1);
    let tr = t.textures.get_mut(&0).unwrap();
    tr.uploads = 1;
    tr.blank = false;
    tr.sampled_sees_writes = false;
    tr.hot_until = u64::MAX;
    let mut scratch = Vec::new();
    let sample_hash = probe_hash(
        Some(&t.host.memory()),
        tr.info.memory as usize,
        tr.info.size,
        Some(&tr.info.layout),
        false,
        tr.partial,
        &mut scratch,
    );
    tr.probe = Some(sample_hash);
    t.write_audit.push_urgent(0);

    let (_, snap) = t.probe_jobs_for_frame(20);
    assert_eq!(snap.rounds[0].len(), 1);
    assert!(snap.rounds[0][0].write_hinted);
    let res = read_probes_with(snap, false);
    let dirty = t.apply_probes(res);
    assert!(
        dirty.iter().any(|j| j.key == 0),
        "write_hinted urgent texture with uploads==1 must force whole read even when sampled pages match"
    );

    // Negative control: without `write_hinted`, an unchanged `uploads == 1` texture is NOT queued.
    let (_, snap2) = t.probe_jobs_for_frame(21);
    assert!(!snap2.rounds[0][0].write_hinted);
    let res2 = read_probes_with(snap2, false);
    let dirty2 = t.apply_probes(res2);
    assert!(
        dirty2.is_empty(),
        "non-hinted unchanged uploads==1 texture must not force whole read"
    );
}

#[test]
fn urgent_requeue_fresh_rotation_and_hot_cursor_isolation() {
    let mem = vec![0x33u8; 4096];
    let count = 96usize;
    let mut t = fixture(&mem, count);
    // Keys 0..40 are steady-state `uploads == 2`; keys 40..96 are `uploads == 1` at the tail.
    for key in 40..count {
        t.textures.get_mut(&key).unwrap().uploads = 1;
    }
    t.hot_cursor = 10;
    t.blank_keys.clear();

    // Queue 48 urgent hits (more than MIN_SYNC_HOT=32) and run with a zero time budget so
    // `read_probes_with` stops after MIN_SYNC_HOT=32; the remaining 16 must be re-queued FIFO.
    for key in 0..48 {
        t.write_audit.push_urgent(key);
    }
    let (_, mut snap) = t.probe_jobs_for_frame(30);
    snap.budget = std::time::Duration::ZERO;
    let res = read_probes_with(snap, false);
    assert_eq!(res.rounds[0].len(), MIN_SYNC_HOT);
    assert_eq!(res.unvisited_urgent, (32..48).collect::<Vec<_>>());
    let _ = t.apply_probes(res);

    // Priority urgent jobs must NOT corrupt `hot_cursor`.
    assert_eq!(t.hot_cursor, 10, "urgent priority jobs must not overwrite hot_cursor");
    // `blank_probe_jobs` must drain the re-queued urgent keys even when `blank_keys` is empty!
    let (_, drip) = t.blank_probe_jobs();
    let drip = drip.expect("blank_probe_jobs must drain pending urgent keys");
    let drip_keys: Vec<usize> = drip.rounds[0].iter().map(|j| j.key).collect();
    assert_eq!(drip_keys, (32..48).collect::<Vec<_>>());
    let _ = t.apply_probes(read_probes_with(drip, false));
    assert!(!t.write_audit.has_urgent());
    assert_eq!(t.hot_cursor, 10, "blank_probe_jobs urgent drip must not overwrite hot_cursor");

    // Tail-fresh rotation: consecutive frames must rotate across all 56 `uploads == 1` tail keys
    // instead of starving older tail keys behind the newest 32 forever.
    let (_, frame_a) = t.probe_jobs_for_frame(31);
    let fresh_a: Vec<usize> = frame_a.rounds[0]
        .iter()
        .filter(|j| j.priority && !j.write_hinted)
        .map(|j| j.key)
        .collect();
    assert_eq!(fresh_a.len(), 32);
    let (_, frame_b) = t.probe_jobs_for_frame(32);
    let fresh_b: Vec<usize> = frame_b.rounds[0]
        .iter()
        .filter(|j| j.priority && !j.write_hinted)
        .map(|j| j.key)
        .collect();
    assert_eq!(fresh_b.len(), 32);
    assert_ne!(
        fresh_a, fresh_b,
        "fresh_cursor must rotate across uploads<=1 tail keys instead of repeating the same 32"
    );
    assert!(
        fresh_a.contains(&40) || fresh_b.contains(&40),
        "older uploads==1 tail key 40 must be reached within two rotated passes (a={fresh_a:?}, b={fresh_b:?})"
    );
    let mut covered: std::collections::HashSet<usize> = fresh_a.iter().copied().collect();
    covered.extend(fresh_b.iter().copied());
    for k in 40..count {
        assert!(
            covered.contains(&k),
            "two rotated passes must cover every uploads==1 tail key (missing {k})"
        );
    }
}

#[test]
fn r8_alpha_atlas_and_single_mip_rgba8_ui_bitmap_probe_rules_and_glyph_budget_exclusion() {
    let r8_layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth: 1,
        mips: 1,
        element_bytes: 1,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let r8_info = TextureInfo {
        dimension: Dimension::Tex2d,
        format: 61, // DXGI_FORMAT_R8_UNORM
        width: 512,
        height: 512,
        depth_or_layers: 1,
        flags: 0,
        layout: r8_layout.clone(),
        memory: std::ptr::null(),
        size: 512 * 512,
    };
    assert!(r8_info.is_alpha_atlas(), "single-mip 2D R8_UNORM in MIN_ALPHA_ATLAS..=PROBE_WHOLE must be an alpha atlas");
    let mut r8_rt = r8_info.clone();
    r8_rt.flags = RENDER_TARGET;
    assert!(!r8_rt.is_alpha_atlas());

    // Single-mip 2D non-RT non-UAV RGBA8/BGRA8 <= 2 MiB matches `awaits_first_write`.
    let ui_layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 256,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let make_ui = |format: u32, size: usize, flags: u32, mips: u32| {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 256,
            depth: 1,
            mips,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        TextureInfo {
            dimension: Dimension::Tex2d,
            format,
            width: 512,
            height: 256,
            depth_or_layers: 1,
            flags,
            layout,
            memory: std::ptr::null(),
            size,
        }
    };
    for fmt in [28, 29, 87, 91] {
        assert!(awaits_first_write(&make_ui(fmt, 512 * 256 * 4, 0, 1)), "fmt {fmt} <= 2 MiB");
    }
    assert!(!awaits_first_write(&make_ui(28, 2 * 1024 * 1024 + 4, 0, 1)), "> 2 MiB excluded");
    assert!(!awaits_first_write(&make_ui(28, 512 * 256 * 4, RENDER_TARGET, 1)), "RT excluded");
    assert!(!awaits_first_write(&make_ui(28, 512 * 256 * 4, UNORDERED_ACCESS, 1)), "UAV excluded");
    assert!(!awaits_first_write(&make_ui(28, 512 * 256 * 4, 0, 2)), "multi-mip excluded");

    // Bounded warm window (`hot_until != u64::MAX`) + whole-hash check on `uploads == 1` even when
    // sampled pages match (catching bottom-half Scaleform/UI tooltip writes on the very next frame).
    let mem = vec![0x77u8; 512 * 256 * 4];
    let mut t = fixture(&mem, 1);
    {
        let tr = t.textures.get_mut(&0).unwrap();
        tr.info.format = 28;
        tr.info.width = 512;
        tr.info.height = 256;
        tr.info.layout = ui_layout;
        tr.info.size = mem.len();
        tr.uploads = 1;
        tr.blank = false;
        tr.sampled_sees_writes = false;
        tr.hot_until = t.sync_serial + u64::from(HOT);
        let mut scratch = Vec::new();
        tr.probe = Some(probe_hash(
            Some(&t.host.memory()),
            tr.info.memory as usize,
            tr.info.size,
            Some(&tr.info.layout),
            false,
            tr.partial,
            &mut scratch,
        ));
    }
    let (_, snap) = t.probe_jobs_for_frame(40);
    assert_eq!(snap.rounds[0].len(), 1);
    assert!(!snap.rounds[0][0].write_hinted);
    let res = read_probes_with(snap, false);
    let dirty = t.apply_probes(res);
    assert!(
        dirty.iter().any(|j| j.key == 0),
        "single-mip RGBA8 UI bitmap in bounded warm window with uploads==1 must trigger whole-hash check"
    );

    // Glyph whole-hash probes must NOT charge elapsed time against `PROBE_PER_FRAME`.
    let glyph_mem = vec![0x11u8; 512 * 512];
    let glyph_t = fixture(&glyph_mem, 1);
    let make_glyph_job = |key: usize| ProbeJob {
        key,
        serial: 1,
        last: None,
        uploads: 1,
        at: glyph_mem.as_ptr() as usize,
        size: glyph_mem.len(),
        layout: Arc::new(r8_layout.clone()),
        partial: false,
        blank: false,
        priority: true,
        write_hinted: false,
    };
    let jobs = ProbeJobs {
        serial: 1,
        frame: 41,
        memory: glyph_t.host.memory(),
        budget: PROBE_BUDGET,
        glyphs: vec![make_glyph_job(0), make_glyph_job(1)],
        rounds: [Vec::new(), Vec::new()],
    };
    let serial_res = read_probes_with(jobs, false);
    assert_eq!(serial_res.glyphs.len(), 2);
    assert!(
        serial_res.elapsed[0] < std::time::Duration::from_micros(50)
            && serial_res.elapsed[1] < std::time::Duration::from_micros(50),
        "glyph whole-hash time must not be charged to results.elapsed: {:?}",
        serial_res.elapsed
    );
}
