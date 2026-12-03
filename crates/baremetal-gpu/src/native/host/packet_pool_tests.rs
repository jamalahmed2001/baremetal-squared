use super::*;
use crate::native::memory::{LET_GO, PoolInfo, PoolObserver};
use baremetal_backend::backend::ComputeBackend;
use baremetal_metal::{mem::Alias, metal::Metal};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[test]
fn native_pool_copies_reach_the_worker_and_hold_backing_through_both_queues() {
    let mode = baremetal_core::switches::METAL_ENCODE_WORKER
        .var()
        .unwrap_or_default();
    if !matches!(mode.as_str(), "1" | "check") {
        return;
    }
    let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else {
        return;
    };
    let host = NativeHost::new(metal);
    let memory = host.memory();
    let register = |id, alias: &Alias| {
        let pool = PoolInfo {
            id,
            base: alias.primary as usize,
            len: alias.len,
            memory_entry: None,
        };
        memory.pool_created(&pool);
        memory.mapped(alias.alias as usize, alias.len, &pool, 0);
        pool
    };
    let source = Alias::new(65_536).unwrap();
    let targets = [Alias::new(65_536).unwrap(), Alias::new(65_536).unwrap()];
    let source_pool = register(1_706_901, &source);
    for (index, target) in targets.iter().enumerate() {
        register(1_706_902 + index, target);
    }
    // SAFETY: no GPU work uses either mapping yet.
    unsafe { source.alias.cast::<u32>().write(0x5816_ac42) };

    let metal = &host.backend;
    let queues = [metal.create_queue().unwrap(), metal.create_queue().unwrap()];
    let gates = [
        Rc::new(metal.create_fence(0).unwrap()),
        Rc::new(metal.create_fence(0).unwrap()),
    ];
    let done = [
        metal.create_fence(0).unwrap(),
        metal.create_fence(0).unwrap(),
    ];
    let before = metal.command_buffers();
    frame_time::report(None);
    for (index, target) in targets.iter().enumerate() {
        let mut list = NativeList::default();
        list.copy_buffer_region(target.alias as u64, source.alias as u64, 4);
        host.execute(
            &queues[index],
            &[&list],
            &[(&gates[index], 1)],
            &[(&done[index], 1)],
        )
        .unwrap();
    }
    let committed_here = metal.command_buffers() - before;

    memory.pool_released(&source_pool);
    host.forget_released();
    let released = || LET_GO.with(|ids| ids.borrow().contains(&source_pool.id));
    let pinned_at_release = !memory.released_backing_idle(&[source_pool.id]);
    let both_pending = done.iter().all(|fence| metal.completed(fence) == 0);

    metal.signal(&gates[0], 1);
    let first_completed = metal.wait(&done[0], 1, 5_000);
    host.let_go_of_pools();
    let held_for_second = !released();
    let second_pending = metal.completed(&done[1]) == 0;
    metal.signal(&gates[1], 1);
    assert!(metal.wait(&done[1], 1, 5_000));
    assert!(first_completed);
    assert!(both_pending);
    assert!(second_pending);
    assert!(held_for_second);
    assert_eq!(pinned_at_release, mode == "1");
    assert_eq!(committed_here, if mode == "1" { 0 } else { 2 });
    for target in &targets {
        // SAFETY: both completion signals follow their GPU writes.
        assert_eq!(unsafe { target.alias.cast::<u32>().read() }, 0x5816_ac42);
    }
    let until = Instant::now() + Duration::from_secs(5);
    while !released() {
        assert!(Instant::now() < until, "the native pool was never retired");
        host.let_go_of_pools();
        std::thread::yield_now();
    }

    if frame_time::enabled() {
        let line = report_frame_line();
        let count = |key| {
            line.split_whitespace()
                .filter_map(|field| field.split_once('='))
                .find_map(|(name, value)| (name == key).then(|| value.parse::<u64>().unwrap()))
                .unwrap_or_else(|| panic!("missing {key} in {line}"))
        };
        let checked = count("encode_packet_checked");
        let differences = count("encode_packet_diff");
        let worker = count("encode_worker_submissions");
        let ordered = count("encode_ordered_submissions");
        assert!(checked > 0);
        assert_eq!(differences, 0);
        assert_eq!((worker, ordered), if mode == "1" { (2, 0) } else { (0, 2) });
        println!(
            "native pool copies mode={mode} checked={checked} differences={differences} worker={worker} ordered={ordered}"
        );
    }
}

pub(in crate::native) fn report_frame_line() -> String {
    let line = Arc::new(Mutex::new(String::new()));
    tracing::subscriber::with_default(FrameLine(line.clone()), || frame_time::report(None));
    line.lock().unwrap().clone()
}

struct FrameLine(Arc<Mutex<String>>);

impl tracing::Subscriber for FrameLine {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "baremetal_metal::frame_time"
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Message<'a>(&'a mut String);
        impl tracing::field::Visit for Message<'_> {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    *self.0 = format!("{value:?}");
                }
            }
        }
        event.record(&mut Message(&mut self.0.lock().unwrap()));
    }
}
