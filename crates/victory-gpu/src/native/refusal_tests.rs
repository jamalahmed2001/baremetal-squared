//! Title submission refused before the GPU still raises signals and value writes (#532).

use super::host::mirror_tests::Recording;
use super::list::NativeList;
use super::memory::{PoolInfo, PoolObserver};
use super::title::Title;

fn title() -> Title<Recording> {
    let t = Title::new(Recording::default(), Default::default());
    t.host.backend.complete_on_submit.set(true);
    t
}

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

#[test]
fn a_queue_signal_whose_fence_cannot_be_made_yet_is_kept() {
    let mut t = title();
    t.ensure_queue(1).unwrap();
    t.host.backend.refuse_fences.set(true);
    t.signal_queue(1, 7, 0, 5);
    t.host.backend.refuse_fences.set(false);
    t.pump();
    assert_eq!(t.fence_value(7, 0), 5, "the queue's signal was dropped");
}

#[test]
fn a_queue_signal_whose_queue_cannot_be_made_yet_is_kept() {
    let mut t = title();
    t.fence(7, 0).unwrap();
    t.host.backend.refuse_queues.set(true);
    t.signal_queue(1, 7, 0, 5);
    t.host.backend.refuse_queues.set(false);
    t.pump();
    assert_eq!(t.fence_value(7, 0), 5, "the queue's signal was dropped");
}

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

#[test]
fn work_held_for_a_released_queue_still_runs() {
    let mut t = title();
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&t, &mem);
    t.ensure_queue(1).unwrap();
    t.fence(7, 0).unwrap();
    t.fence(8, 0).unwrap();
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
