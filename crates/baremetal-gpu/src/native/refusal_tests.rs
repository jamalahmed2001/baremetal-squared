//! A title submission refused before it reaches the GPU still raises what it owes: the queue's
//! fence signals and the lists' bottom-of-pipe value writes, which a waiter has no other way to
//! see (#532). One test per refusal point on the title side; the backend's own refusals (a pass
//! that cannot be encoded, a split piece that cannot start, a command buffer that never
//! committed) are tested with it. CPU only: `Recording` never asks for a Metal device.

use super::host::mirror_tests::Recording;
use super::list::NativeList;
use super::memory::{PoolInfo, PoolObserver};
use super::title::Title;

fn title() -> Title<Recording> {
    let t = Title::new(Recording::default(), Default::default());
    t.host.backend.complete_on_submit.set(true);
    t
}

/// A pool of real memory shown to the title at an alias address.
fn aliased_pool(t: &Title<Recording>, mem: &[u8]) -> u64 {
    let base = mem.as_ptr() as usize;
    let alias = (base + 0x8000_0000) & !0xfff;
    let pool = PoolInfo {
        id: 1,
        base,
        len: mem.len(),
        memory_entry: None,
    };
    t.host.memory().mapped(alias, pool.len, &pool, 0);
    alias as u64
}

fn filling(at: u64, len: usize, value: u8) -> NativeList<Recording> {
    let mut list = NativeList::default();
    list.fill(at, len, value);
    list
}

/// A queue's Signal that the backend refuses to queue is retained and queued again by the next
/// pump, not dropped.
#[test]
fn a_refused_queue_signal_is_queued_again() {
    let mut t = title();
    t.ensure_queue(1).unwrap();
    t.fence(7, 0).unwrap();
    t.host.backend.refuse_submits.set(true);
    t.signal_queue(1, 7, 0, 5);
    assert_eq!(t.fence_value(7, 0), 0, "the backend refused it");
    t.host.backend.refuse_submits.set(false);
    t.pump();
    assert_eq!(
        t.fence_value(7, 0),
        5,
        "the refused signal was not queued again"
    );
}

/// A queue's Signal whose backend fence cannot be made yet is kept, and reaches the fence once
/// the fence can be made: dropped, every waiter on the value waits forever.
#[test]
fn a_queue_signal_whose_fence_cannot_be_made_yet_is_kept() {
    let mut t = title();
    t.ensure_queue(1).unwrap();
    t.host.backend.refuse_fences.set(true);
    t.signal_queue(1, 7, 0, 5);
    t.host.backend.refuse_fences.set(false);
    // The pump asks the backend again at most every `UNMADE_RETRY` (#486): skip the wait.
    t.retry_unmade_now();
    t.pump();
    assert_eq!(t.fence_value(7, 0), 5, "the queue's signal was dropped");
}

/// The same for a Signal on a queue whose backend queue cannot be made yet.
#[test]
fn a_queue_signal_whose_queue_cannot_be_made_yet_is_kept() {
    let mut t = title();
    t.fence(7, 0).unwrap();
    t.host.backend.refuse_queues.set(true);
    t.signal_queue(1, 7, 0, 5);
    t.host.backend.refuse_queues.set(false);
    // The pump asks the backend again at most every `UNMADE_RETRY` (#486): skip the wait.
    t.retry_unmade_now();
    t.pump();
    assert_eq!(t.fence_value(7, 0), 5, "the queue's signal was dropped");
}

/// A submission to a queue whose backend queue cannot be made never reaches the GPU: its value
/// writes are paid on the CPU, as for a command buffer that never committed, and its queue's
/// later Signal still comes.
#[test]
fn a_submission_whose_queue_cannot_be_made_pays_its_value_writes_on_the_cpu() {
    let mut t = title();
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&t, &mem);
    t.fence(7, 0).unwrap();
    t.host.backend.refuse_queues.set(true);
    t.submit_synced(1, vec![(filling(alias + 0x100, 8, 0xAB), Vec::new())]);
    assert_eq!(&mem[0x100..0x108], &[0xAB; 8], "the value write was lost");
    t.host.backend.refuse_queues.set(false);
    t.signal_queue(1, 7, 0, 1);
    assert_eq!(
        t.fence_value(7, 0),
        1,
        "the queue's signal after it was lost"
    );
}

/// Work held for a queue the title releases before the work may run still runs: the backend
/// queue is made again for it, where it was dropped with its value writes.
#[test]
fn work_held_for_a_released_queue_still_runs() {
    let mut t = title();
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&t, &mem);
    t.ensure_queue(1).unwrap();
    t.fence(7, 0).unwrap();
    t.fence(8, 0).unwrap();
    // Queue 1 waits for fence 7, so its list and its Signal of fence 8 are held.
    t.wait_queue(1, 7, 0, 1);
    t.submit_synced(1, vec![(filling(alias + 0x100, 8, 0xAB), Vec::new())]);
    t.signal_queue(1, 8, 0, 1);
    assert_eq!(
        t.host.backend.passes_submitted.get(),
        0,
        "held behind the wait"
    );
    t.forget_queue(1);
    t.signal_cpu(7, 0, 1);
    assert_eq!(
        t.host.backend.passes_submitted.get(),
        1,
        "the held list was dropped"
    );
    assert_eq!(t.fence_value(8, 0), 1, "the held signal was lost");
}

/// A twin written by unordered access, then a depth clear whose submission `refuse` makes lose
/// the copy of the twin into the depth texture before it. Resubmitted, the clear must plan that
/// copy again (#20).
#[cfg(target_os = "macos")]
fn twin_copy_is_planned_again_after(refuse: impl Fn(&super::host::mirror_tests::Recording, bool)) {
    use super::host::NativeHost;
    use crate::descriptor::View;
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::{Format, HeapKind, TextureDesc};

    let h = NativeHost::new(super::host::mirror_tests::Recording::default());
    let q = h.backend.create_queue().unwrap();
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    h.heap(HeapKind::Resource, start, 8).unwrap();
    let key = start as usize ^ 0x77ce;
    let desc = TextureDesc::d2(Format::D32Float, 8, 8);
    let depth = h.texture(&desc).unwrap();
    h.register_texture(key, &depth);
    h.register_depth(key, &depth, &desc);
    crate::descriptor::record(
        start,
        View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
    );
    assert!(h.mirror(start).unwrap());

    // An unordered access clear writes the twin: its side is newer.
    let mut write = NativeList::default();
    write.clear_render_target(&h.twin_plane_of(key, 0).unwrap(), [1.0; 4]);
    h.execute(&q, &[&write], &[], &[]).unwrap();

    let mut test = NativeList::default();
    test.clear_depth(&depth, 0.5);
    refuse(&h.backend, true);
    assert!(h.execute(&q, &[&test], &[], &[]).is_err());
    refuse(&h.backend, false);
    let copies = h.twin_copies();
    h.execute(&q, &[&test], &[], &[]).unwrap();
    assert_eq!(
        h.twin_copies(),
        copies + 1,
        "the lost copy left the depth side marked newer"
    );
    crate::descriptor::forget(key);
}

/// A command buffer that never committed ran none of its twin copies.
#[cfg(target_os = "macos")]
#[test]
fn a_lost_submission_leaves_the_newer_side_of_a_depth_twin_as_it_was() {
    twin_copy_is_planned_again_after(|b, on| b.refuse_submits.set(on));
}

/// A committed command buffer without the blit pass of a twin copy (a pass the backend could
/// not encode, or one of a piece that never started) did not run that copy.
#[cfg(target_os = "macos")]
#[test]
fn a_refused_twin_copy_pass_leaves_the_newer_side_of_its_twin_as_it_was() {
    twin_copy_is_planned_again_after(|b, on| b.refuse_blits.set(on));
}
