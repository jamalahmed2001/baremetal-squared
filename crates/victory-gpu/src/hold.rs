//! Work a queue holds back (decision 0007, "Queues wait on memory values").
//!
//! The console's lists wait on memory values (`Wait32BitValueX`,
//! `Wait64BitValueX`) that lists on other queues write at their end
//! (`Write32/64BitValueBottomOfPipeX`): Grand Theft Auto VI's four compute
//! queues start each list with a wait for the frame's value of a word that
//! a graphics list writes, and some lists wait again after their first
//! commands. Our submissions run to completion when the title makes them,
//! so a queue here is a FIFO of what the title submitted to it: segments of
//! lists (a list is cut where it waits after commands, `crate::list`), its
//! Signals and its fence Waits, in their order. The head of a queue runs
//! once its waits hold; consecutive heads that may run go to the host GPU
//! together (a piece) unless [`World::flush_each_segment`] is set (feed-ahead /
//! frame-depth ≥ 2: one segment per piece so a promoted wait can sit between
//! commits); after every piece the heads of all queues are tested again until
//! none can move. Order within a queue never changes, only the interleaving
//! across queues.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Serializes Held map take/put/push so TITLE-free pumps own a queue FIFO exclusively.
static FIFO_MAP_BUSY: AtomicBool = AtomicBool::new(false);

fn with_fifo_map<R>(f: impl FnOnce() -> R) -> R {
    while FIFO_MAP_BUSY.swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let r = f();
    FIFO_MAP_BUSY.store(false, Ordering::Release);
    r
}

/// A wait for a memory value, as a list records it: the value at `address`
/// (`bytes` 4 or 8, the 32-bit form masked) compared with `reference` by a
/// D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWait {
    pub(crate) address: u64,
    pub(crate) bytes: u8,
    pub(crate) comparison: u32,
    pub(crate) reference: u64,
    pub(crate) mask: u64,
}

/// D3D12 comparison functions (`D3D12_COMPARISON_FUNC`).
const NEVER: u32 = 1;
const LESS: u32 = 2;
const EQUAL: u32 = 3;
const LESS_EQUAL: u32 = 4;
const GREATER: u32 = 5;
const NOT_EQUAL: u32 = 6;
const GREATER_EQUAL: u32 = 7;
const ALWAYS: u32 = 8;

impl ValueWait {
    /// Whether it holds with `read` giving the memory's value: `None` for a
    /// comparison we do not know (counted by the caller, taken as holding)
    /// and `Some(false)` for memory that cannot be read (taken as not holding).
    pub(crate) fn holds(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        let Some(raw) = read(self.address, self.bytes) else {
            return Some(false);
        };
        let value = raw & self.mask;
        let reference = self.reference;
        Some(match self.comparison {
            NEVER => false,
            LESS => value < reference,
            EQUAL => value == reference,
            LESS_EQUAL => value <= reference,
            GREATER => value > reference,
            NOT_EQUAL => value != reference,
            GREATER_EQUAL => value >= reference,
            _ => true,
        })
    }
}

/// What a queue holds, in its order.
#[derive(Clone, Debug)]
pub(crate) enum Item<S> {
    /// A list segment and the waits at its start.
    Segment(S, Vec<ValueWait>),
    /// A fence Signal: the fence and its value.
    Signal(usize, u64),
    /// A fence Wait: until the fence reaches the value.
    FenceWait(usize, u64),
}

/// Shared rule for serial pump and split COMMIT: a Signal/Present leaves the FIFO
/// only when the attempt succeeds (`World::signal` / `signal_held`).
#[inline]
pub(crate) fn signal_leaves_queue(succeeded: bool) -> bool {
    succeeded
}

/// Push a Signal back to the FIFO front (split COMMIT when [`signal_leaves_queue`] is false).
pub(crate) fn requeue_signal_front<S>(fifo: &mut Fifo<S>, token: usize, value: u64) {
    fifo.push_front((Item::Signal(token, value), Instant::now(), true));
}

/// Shape of a held item for split-check queue compares (no segment payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ItemShape {
    Segment { waits: usize },
    Signal { token: usize, value: u64 },
    FenceWait { token: usize, value: u64 },
}

impl<S> Item<S> {
    pub(crate) fn shape(&self) -> ItemShape {
        match self {
            Item::Segment(_, waits) => ItemShape::Segment {
                waits: waits.len(),
            },
            Item::Signal(token, value) => ItemShape::Signal {
                token: *token,
                value: *value,
            },
            Item::FenceWait(token, value) => ItemShape::FenceWait {
                token: *token,
                value: *value,
            },
        }
    }
}

/// Work completed by a pump.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Pumped {
    /// Pieces given to the host GPU, and the segments in them.
    pub(crate) pieces: u32,
    pub(crate) segments: u32,
    /// Of those, segments that had waited (not run when submitted): their
    /// queue and how long.
    pub(crate) waited: Vec<(usize, Duration)>,
    /// Tokens of fence waits popped from the queues during this pump.
    pub(crate) retired_waits: Vec<usize>,
    /// Waits with a comparison we do not know (taken as holding).
    pub(crate) unknown: u32,
    pub(crate) advanced: bool,
}

/// Every queue's held work. Per-queue FIFOs live in a map so one queue can be
/// taken out, pumped, and put back without mutating another queue's deque.
pub(crate) struct Held<S> {
    queues: BTreeMap<usize, Fifo<S>>,
}

/// A queue's items, each with when it was pushed and whether it is fresh
/// (not yet found waiting).
pub(crate) type Fifo<S> = VecDeque<(Item<S>, Instant, bool)>;

impl<S> Default for Held<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Held<S> {
    pub(crate) fn new() -> Self {
        Held {
            queues: BTreeMap::new(),
        }
    }

    /// Take one queue's FIFO (empty if none). Caller pumps it, then [`put_fifo`].
    pub(crate) fn take_fifo(&mut self, queue: usize) -> Fifo<S> {
        with_fifo_map(|| self.queues.remove(&queue).unwrap_or_default())
    }

    /// Restore a queue FIFO after a TITLE-free pump (drops empties).
    pub(crate) fn put_fifo(&mut self, queue: usize, fifo: Fifo<S>) {
        with_fifo_map(|| {
            if !fifo.is_empty() {
                self.queues.insert(queue, fifo);
            }
        })
    }
}

/// What the pump needs from the outside world.
pub(crate) struct World<'a, S> {
    /// A memory value (address, bytes).
    pub(crate) read: &'a dyn Fn(u64, u8) -> Option<u64>,
    /// A fence's value.
    pub(crate) fence: &'a dyn Fn(usize) -> u64,
    /// Runs a piece (a queue, its segments in order) to completion, the
    /// bottom-of-pipe writes included.
    pub(crate) run: &'a mut dyn FnMut(usize, Vec<S>),
    /// Attempts a signal or ordered action; false leaves it at the FIFO head for retry.
    pub(crate) signal: &'a mut dyn FnMut(usize, u64) -> bool,
    /// When set, each ready segment is its own piece (GPU wait between commits).
    pub(crate) flush_each_segment: bool,
    /// Stop after this many pieces (`None` = drain). Feed-ahead re-promotes between pieces.
    pub(crate) max_pieces: Option<u32>,
}

impl<S> Held<S> {
    /// Appends `item` to `queue`'s FIFO, marked fresh: whether it waited is
    /// decided by its first test.
    pub(crate) fn push(&mut self, queue: usize, item: Item<S>) {
        let now = Instant::now();
        with_fifo_map(|| {
            self.queues
                .entry(queue)
                .or_default()
                .push_back((item, now, true));
        })
    }

    /// Runs every queue's heads that may run, until none can (or [`World::max_pieces`]).
    pub(crate) fn pump(&mut self, w: &mut World<S>) -> Pumped {
        self.pump_filter(w, None)
    }

    /// Drain only `queue`'s pending FIFO (per-title-queue execute). Other queues stay pending.
    /// The FIFO is taken under map order so a TITLE-free pump owns it exclusively.
    pub(crate) fn pump_queue(&mut self, queue: usize, w: &mut World<S>) -> Pumped {
        let mut fifo = self.take_fifo(queue);
        let done = pump_fifo(queue, &mut fifo, w);
        self.put_fifo(queue, fifo);
        done
    }

    fn pump_filter(&mut self, w: &mut World<S>, only: Option<usize>) -> Pumped {
        if let Some(q) = only {
            return self.pump_queue(q, w);
        }
        let mut done = Pumped::default();
        let limit = w.max_pieces.unwrap_or(u32::MAX);
        'outer: loop {
            let mut moved = false;
            let keys: Vec<usize> = with_fifo_map(|| self.queues.keys().copied().collect());
            for queue in keys {
                if done.pieces >= limit {
                    break 'outer;
                }
                let mut fifo = self.take_fifo(queue);
                let part = pump_fifo_limited(queue, &mut fifo, w, limit.saturating_sub(done.pieces));
                self.put_fifo(queue, fifo);
                done.pieces += part.pieces;
                done.segments += part.segments;
                done.waited.extend(part.waited);
                done.retired_waits.extend(part.retired_waits);
                done.unknown += part.unknown;
                if part.pieces > 0 || part.advanced {
                    moved = true;
                    done.advanced = true;
                }
                if done.pieces >= limit {
                    break 'outer;
                }
            }
            if !moved {
                break;
            }
        }
        done
    }

    /// How many items `queue` still holds (for per-queue pending tests).
    pub(crate) fn pending_len(&self, queue: usize) -> usize {
        with_fifo_map(|| self.queues.get(&queue).map(|items| items.len()).unwrap_or(0))
    }

    /// Queue ids that currently hold work.
    /// Per-queue item shapes (sorted by queue id) for split-check queue compares.
    pub(crate) fn queue_shapes(&self) -> Vec<(usize, Vec<ItemShape>)> {
        with_fifo_map(|| {
            self.queues
                .iter()
                .map(|(q, items)| {
                    (
                        *q,
                        items
                            .iter()
                            .map(|(item, ..)| item.shape())
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        })
    }

    pub(crate) fn pending_queues(&self) -> Vec<usize> {
        with_fifo_map(|| self.queues.keys().copied().collect())
    }

    /// The queues still holding work: (queue, items, how long the head
    /// waited, the head's waits that do not hold).
    pub(crate) fn blocked(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<(usize, usize, Duration, Vec<ValueWait>)> {
        with_fifo_map(|| {
            self.queues
                .iter()
                .filter_map(|(q, items)| {
                    let (head, since, _) = items.front()?;
                    let unmet = match head {
                        Item::Segment(_, waits) => waits.iter().filter(|w| w.holds(read) == Some(false)).copied().collect(),
                        _ => Vec::new(),
                    };
                    Some((*q, items.len(), since.elapsed(), unmet))
                })
                .collect()
        })
    }

    /// Whether no queue holds anything.
    pub(crate) fn is_empty(&self) -> bool {
        with_fifo_map(|| self.queues.is_empty())
    }

    /// Cloned segments held on every queue (map locked for the snapshot).
    pub(crate) fn cloned_segments(&self) -> Vec<S>
    where
        S: Clone,
    {
        with_fifo_map(|| {
            self.queues
                .iter()
                .flat_map(|(_, items)| items.iter())
                .filter_map(|(item, ..)| match item {
                    Item::Segment(s, _) => Some(s.clone()),
                    _ => None,
                })
                .collect()
        })
    }

    /// Whether `queue` holds anything.
    pub(crate) fn holds_work(&self, queue: usize) -> bool {
        with_fifo_map(|| self.queues.get(&queue).is_some_and(|items| !items.is_empty()))
    }

    /// Kind of the head item on `queue`, for stall lines (`segment` / `signal` / `fence_wait`).
    pub(crate) fn head_kind(&self, queue: usize) -> Option<&'static str> {
        with_fifo_map(|| {
            self.queues.get(&queue).and_then(|items| {
                match items.front()? {
                    (Item::Segment(..), ..) => Some("segment"),
                    (Item::Signal(..), ..) => Some("signal"),
                    (Item::FenceWait(..), ..) => Some("fence_wait"),
                }
            })
        })
    }

    /// Clear memory waits on segment heads when `promote` returns Some(payload).
    pub(crate) fn take_promotable_segment_waits<T>(
        &mut self,
        mut promote: impl FnMut(&[ValueWait]) -> Option<T>,
    ) -> Vec<(usize, T)> {
        with_fifo_map(|| {
            let mut out = Vec::new();
            for (q, items) in &mut self.queues {
                let Some((Item::Segment(_, waits), _, _)) = items.front_mut() else {
                    continue;
                };
                if waits.is_empty() {
                    continue;
                }
                let Some(payload) = promote(waits) else {
                    continue;
                };
                waits.clear();
                out.push((*q, payload));
            }
            out
        })
    }

    /// Pop fence-wait heads that `want(token, value)` accepts.
    pub(crate) fn take_promotable_fence_waits(
        &mut self,
        mut want: impl FnMut(usize, u64) -> bool,
    ) -> Vec<(usize, usize, u64)> {
        with_fifo_map(|| {
            let mut out = Vec::new();
            for (q, items) in &mut self.queues {
                let Some((Item::FenceWait(token, value), _, _)) = items.front() else {
                    continue;
                };
                if !want(*token, *value) {
                    continue;
                }
                let Some((Item::FenceWait(token, value), _, _)) = items.pop_front() else {
                    continue;
                };
                out.push((*q, token, value));
            }
            self.queues.retain(|_, items| !items.is_empty());
            out
        })
    }

    /// Releases work held longer than `limit` at the heads of blocked
    /// queues, as if its waits held: the count of segments forced.
    // shortcut: a safety valve against waits nothing will satisfy (a write
    // we do not emulate), which would hold the title's fences back until
    // its 30 s watchdog ends the run; remove once runs show it never fires.
    pub(crate) fn force_older_than(&mut self, limit: Duration) -> Vec<(usize, Vec<ValueWait>)> {
        with_fifo_map(|| {
            let mut forced = Vec::new();
            for (q, items) in &mut self.queues {
                if let Some((Item::Segment(_, waits), since, _)) = items.front_mut()
                    && since.elapsed() >= limit
                {
                    forced.push((*q, std::mem::take(waits)));
                }
            }
            forced
        })
    }
}

fn pump_fifo<S>(queue: usize, items: &mut Fifo<S>, w: &mut World<S>) -> Pumped {
    pump_fifo_limited(queue, items, w, u32::MAX)
}

fn pump_fifo_limited<S>(queue: usize, items: &mut Fifo<S>, w: &mut World<S>, max_pieces: u32) -> Pumped {
    let mut done = Pumped::default();
    let limit = max_pieces.min(w.max_pieces.unwrap_or(u32::MAX));
    loop {
        if done.pieces >= limit {
            break;
        }
        let mut piece = Vec::new();
        let mut moved = false;
        loop {
            let ready = match items.front_mut() {
                None => false,
                Some((Item::Segment(_, waits), since, fresh)) => {
                    let mut ok = true;
                    for wait in waits.iter() {
                        match wait.holds(w.read) {
                            Some(true) => {}
                            Some(false) => ok = false,
                            None => done.unknown += 1,
                        }
                    }
                    if !ok {
                        *fresh = false;
                    } else if !*fresh {
                        done.waited.push((queue, since.elapsed()));
                    }
                    ok
                }
                Some((Item::Signal(token, value), ..)) => {
                    if !piece.is_empty() {
                        (w.run)(queue, std::mem::take(&mut piece));
                        done.pieces += 1;
                        if done.pieces >= limit {
                            moved = true;
                            break;
                        }
                    }
                    // Pop only when signal succeeds (same rule as split COMMIT re-queue).
                    signal_leaves_queue((w.signal)(*token, *value))
                }
                Some((Item::FenceWait(fence, value), _, fresh)) => {
                    let ok = (w.fence)(*fence) >= *value;
                    if !ok {
                        *fresh = false;
                    }
                    ok
                }
            };
            if !ready {
                break;
            }
            moved = true;
            match items.pop_front().map(|(item, ..)| item) {
                Some(Item::Segment(s, _)) => {
                    piece.push(s);
                    done.segments += 1;
                    if w.flush_each_segment {
                        (w.run)(queue, std::mem::take(&mut piece));
                        done.pieces += 1;
                        if done.pieces >= limit {
                            break;
                        }
                    }
                }
                Some(Item::FenceWait(token, _)) => done.retired_waits.push(token),
                Some(Item::Signal(..)) | None => {}
            }
        }
        if !piece.is_empty() {
            (w.run)(queue, piece);
            done.pieces += 1;
            moved = true;
        }
        if !moved || done.pieces >= limit {
            break;
        }
        done.advanced = true;
    }
    done
}

/// Queue-local translate output: no shared host mutation (VICTORY_EXEC=split).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Translated<S> {
    Piece(Vec<S>),
    Signal(usize, u64),
    RetireWait(usize),
}

/// Walk `items` like [`pump_fifo`], emitting effects instead of running them.
/// Blocked heads stay on the FIFO. Pure w.r.t. shared host state.
pub(crate) fn translate_fifo<S: Clone>(
    items: &mut Fifo<S>,
    read: &dyn Fn(u64, u8) -> Option<u64>,
    fence: &dyn Fn(usize) -> u64,
) -> Vec<Translated<S>> {
    let mut out = Vec::new();
    let mut piece = Vec::new();
    loop {
        let ready = match items.front_mut() {
            None => false,
            Some((Item::Segment(_, waits), _, fresh)) => {
                let mut ok = true;
                for wait in waits.iter() {
                    match wait.holds(read) {
                        Some(true) => {}
                        Some(false) => ok = false,
                        None => {}
                    }
                }
                if !ok {
                    *fresh = false;
                }
                ok
            }
            Some((Item::Signal(..), ..)) => {
                if !piece.is_empty() {
                    out.push(Translated::Piece(std::mem::take(&mut piece)));
                }
                true
            }
            Some((Item::FenceWait(token, value), _, fresh)) => {
                let ok = fence(*token) >= *value;
                if !ok {
                    *fresh = false;
                }
                ok
            }
        };
        if !ready {
            break;
        }
        match items.pop_front().map(|(item, ..)| item) {
            Some(Item::Segment(s, _)) => piece.push(s),
            Some(Item::Signal(token, value)) => out.push(Translated::Signal(token, value)),
            Some(Item::FenceWait(token, _)) => out.push(Translated::RetireWait(token)),
            None => {}
        }
    }
    if !piece.is_empty() {
        out.push(Translated::Piece(piece));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Memory, fences and a log of what ran, for a recording executor.
    #[derive(Default)]
    struct Fake {
        memory: HashMap<u64, u64>,
        fences: HashMap<usize, u64>,
        log: Vec<String>,
        /// Bottom-of-pipe writes of each segment: (address, value).
        writes: HashMap<&'static str, Vec<(u64, u64)>>,
    }

    fn ge(address: u64, reference: u64) -> ValueWait {
        ValueWait { address, bytes: 8, comparison: GREATER_EQUAL, reference, mask: u64::MAX }
    }

    fn pump(held: &mut Held<&'static str>, fake: &RefCell<Fake>) -> Pumped {
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        let fence = |f: usize| *fake.borrow().fences.get(&f).unwrap_or(&0);
        let mut run = |q: usize, segments: Vec<&'static str>| {
            let mut f = fake.borrow_mut();
            for s in &segments {
                for (a, v) in f.writes.get(s).cloned().unwrap_or_default() {
                    f.memory.insert(a, v);
                }
            }
            f.log.push(format!("q{q}: {}", segments.join(" ")));
        };
        let mut signal = |fence: usize, value: u64| {
            let mut f = fake.borrow_mut();
            f.fences.insert(fence, value);
            f.log.push(format!("signal {fence} {value}"));
            true
        };
        held.pump(&mut World {
            read: &read,
            fence: &fence,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: false,
            max_pieces: None,
        })
    }

    #[test]
    fn blocked_pumps_check_only_the_head_and_report_each_satisfied_wait_once() {
        let mut held = Held::<()>::new();
        for token in 0..1024 {
            held.push(1, Item::FenceWait(token, 1));
        }
        let value = std::cell::Cell::new(0);
        let checked = RefCell::new(Vec::new());
        let mut world = World {
            read: &|_, _| None,
            fence: &|token| {
                checked.borrow_mut().push(token);
                value.get()
            },
            run: &mut |_, _| unreachable!(),
            signal: &mut |_, _| unreachable!(),
            flush_each_segment: false,
            max_pieces: None,
        };
        for _ in 0..2 {
            assert!(held.pump(&mut world).retired_waits.is_empty());
            assert_eq!(checked.take(), [0]);
        }

        value.set(1);
        let tokens: Vec<_> = (0..1024).collect();
        assert_eq!(held.pump(&mut world).retired_waits, tokens);
        assert_eq!(checked.take(), tokens);
        assert!(held.pump(&mut world).retired_waits.is_empty());
        assert!(checked.take().is_empty());
    }

    #[test]
    fn a_pending_action_holds_only_its_own_queue() {
        let mut held = Held::new();
        held.push(1, Item::Segment("render", vec![]));
        held.push(1, Item::Signal(10, 0));
        held.push(1, Item::Segment("after present", vec![]));
        held.push(2, Item::Segment("independent", vec![]));
        let log = RefCell::new(Vec::new());
        let ready = std::cell::Cell::new(false);
        let mut run = |_, pieces: Vec<&'static str>| log.borrow_mut().extend(pieces);
        let mut signal = |_, _| {
            if !ready.get() { return false; }
            log.borrow_mut().push("present");
            true
        };
        let mut world = World {
            read: &|_, _| None,
            fence: &|_| 0,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: false,
            max_pieces: None,
        };
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["render", "independent"]);
        ready.set(true);
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["render", "independent", "present", "after present"]);
        assert!(held.is_empty());
    }

    #[test]
    fn pump_queue_drains_only_that_queues_pending_fifo() {
        let mut held = Held::new();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Segment("b", vec![]));
        held.push(2, Item::Segment("x", vec![]));
        held.push(2, Item::Segment("y", vec![]));
        let log = RefCell::new(Vec::new());
        let mut run = |q, pieces: Vec<&'static str>| {
            log.borrow_mut().push(format!("q{q}:{}", pieces.join("+")));
        };
        let mut signal = |_, _| true;
        let mut world = World {
            read: &|_, _| None,
            fence: &|_| 0,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: false,
            max_pieces: None,
        };
        held.pump_queue(1, &mut world);
        assert_eq!(*log.borrow(), ["q1:a+b"]);
        assert_eq!(held.pending_len(1), 0);
        assert_eq!(held.pending_len(2), 2);
        held.pump_queue(2, &mut world);
        assert_eq!(*log.borrow(), ["q1:a+b", "q2:x+y"]);
        assert!(held.is_empty());
    }

    #[test]
    fn put_fifo_replaces_and_drops_concurrent_push() {
        let mut held = Held::new();
        held.push(1, Item::Segment("seg", vec![]));
        held.push(1, Item::Signal(9, 1));
        let mut taken = held.take_fifo(1);
        assert_eq!(taken.len(), 2);
        assert!(held.is_empty());
        // Guest Signal while FIFOs are checked out (translate→commit gap without a gate).
        held.push(1, Item::Signal(99, 2));
        assert_eq!(held.pending_len(1), 1);
        held.put_fifo(1, std::mem::take(&mut taken));
        assert_eq!(held.pending_len(1), 2, "remainder restored");
        let shapes: Vec<_> = held
            .queue_shapes()
            .into_iter()
            .flat_map(|(_, s)| s)
            .collect();
        assert!(
            !shapes.iter().any(|s| matches!(s, ItemShape::Signal { token: 99, .. })),
            "concurrent Signal 99 must be gone after put_fifo replace"
        );
    }

    #[test]
    fn take_fifo_gives_exclusive_ownership_across_queues() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        let mut held = Held::new();
        held.push(1, Item::Segment("a", vec![]));
        held.push(2, Item::Segment("x", vec![]));
        let barrier = Barrier::new(2);
        let overlap = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let addr = &raw mut held as usize;
        std::thread::scope(|scope| {
            for q in [1usize, 2] {
                let barrier = &barrier;
                let overlap = &overlap;
                let peak = &peak;
                scope.spawn(move || {
                    // SAFETY: take_fifo/put_fifo serialize the map; each thread owns one FIFO.
                    let h = unsafe { &mut *(addr as *mut Held<&'static str>) };
                    let mut fifo = h.take_fifo(q);
                    let c = overlap.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(c, Ordering::SeqCst);
                    barrier.wait();
                    overlap.fetch_sub(1, Ordering::SeqCst);
                    assert_eq!(fifo.len(), 1);
                    fifo.clear();
                    h.put_fifo(q, fifo);
                });
            }
        });
        assert!(
            peak.load(Ordering::SeqCst) >= 2,
            "both FIFOs must be owned at once"
        );
        assert!(held.is_empty());
    }

    /// A backend submission error must return false to Held. The producer
    /// signal remains before its following work and cannot release a consumer.
    #[test]
    fn a_failed_signal_is_retried_in_order_without_replaying_work() {
        let mut held = Held::new();
        held.push(1, Item::Segment("producer", vec![]));
        held.push(1, Item::Signal(10, 7));
        held.push(1, Item::Segment("after signal", vec![]));
        held.push(2, Item::FenceWait(10, 7));
        held.push(2, Item::Segment("consumer", vec![]));
        held.push(3, Item::Segment("independent", vec![]));
        let log = RefCell::new(Vec::new());
        let completed = std::cell::Cell::new(0);
        let failing = std::cell::Cell::new(true);
        let mut run = |_, pieces: Vec<&'static str>| log.borrow_mut().extend(pieces);
        let mut signal = |fence, value| {
            assert_eq!((fence, value), (10, 7));
            if failing.get() { return false; }
            log.borrow_mut().push("signal submitted");
            completed.set(value);
            true
        };
        let fence = |_| completed.get();
        let mut world = World {
            read: &|_, _| None,
            fence: &fence,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: false,
            max_pieces: None,
        };
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["producer", "independent"]);
        assert!(held.holds_work(1) && held.holds_work(2));
        failing.set(false);
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["producer", "independent", "signal submitted", "after signal", "consumer"]);
        assert!(held.is_empty());
    }

    #[test]
    fn comparisons_test_the_masked_value() {
        let read = |_, _| Some(0x1_0000_0005);
        let w = |comparison, reference| ValueWait { address: 8, bytes: 4, comparison, reference, mask: 0xffff_ffff };
        let expect = [(NEVER, false), (LESS, false), (EQUAL, true), (LESS_EQUAL, true), (GREATER, false), (NOT_EQUAL, false), (GREATER_EQUAL, true), (ALWAYS, true)];
        for (cmp, holds) in expect {
            assert_eq!(w(cmp, 5).holds(&read), Some(holds), "comparison {cmp}");
        }
        assert_eq!(w(LESS, 6).holds(&read), Some(true));
        assert_eq!(w(GREATER, 4).holds(&read), Some(true));
        assert_eq!(w(0, 5).holds(&read), None, "unknown comparison");
        assert_eq!(w(9, 5).holds(&read), None);
        assert_eq!(w(EQUAL, 5).holds(&|_, _| None), Some(false), "unreadable memory");
    }

    #[test]
    fn unreadable_memory_holds_the_queue_without_counting_unknown() {
        let mut held = Held::default();
        let wait = ge(0x100, 1);
        held.push(2, Item::Segment("waiter", vec![wait]));
        let mut ran = Vec::new();
        let read = |_, _| None;
        let fence = |_| 0;
        let mut run = |q, segs: Vec<&'static str>| ran.push((q, segs));
        let mut signal = |_, _| true;
        let p = held.pump(&mut World {
            read: &read,
            fence: &fence,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: false,
            max_pieces: None,
        });
        assert_eq!((p.pieces, p.segments, p.unknown), (0, 0, 0));
        assert!(!p.advanced);
        assert!(ran.is_empty());
        assert!(held.holds_work(2));
        let blocked = held.blocked(&read);
        assert_eq!(blocked.len(), 1);
        assert_eq!(blocked[0].3, vec![wait]);
    }

    /// The compute queue's list waits for a value the graphics queue's list
    /// writes at its end: it runs after it.
    #[test]
    fn a_list_waits_for_another_queues_write() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
        let mut held = Held::default();
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.pieces, p.segments), (0, 0), "held: the value is not there");
        assert!(held.holds_work(2));
        held.push(1, Item::Segment("draw", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: draw", "q2: depth"]);
        assert_eq!((p.pieces, p.segments, p.waited.len()), (2, 2, 1));
        assert!(p.advanced);
        assert_eq!(p.waited[0].0, 2);
        assert!(!held.holds_work(2));
    }

    #[test]
    fn a_wait_that_holds_defers_nothing() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 9);
        let mut held = Held::default();
        held.push(2, Item::Segment("a", vec![ge(0x100, 7)]));
        held.push(2, Item::Segment("b", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: a b"], "one piece");
        assert_eq!((p.pieces, p.waited.len()), (1, 0));
    }

    /// A list's second segment waits for a value the other queue writes
    /// after reading what the first segment wrote: the cut is what lets
    /// both make progress.
    #[test]
    fn chained_waits_across_two_queues() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("c1", vec![(0x10, 1)]);
            f.writes.insert("g1", vec![(0x20, 1)]);
            f.writes.insert("c2", vec![(0x30, 1)]);
        }
        let mut held = Held::default();
        // Compute: [wait 0x08][c1, writes 0x10][wait 0x20][c2, writes 0x30].
        held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
        held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
        // Graphics: [g0, writes 0x08], [wait 0x10][g1, writes 0x20], [wait 0x30][g2].
        held.push(1, Item::Segment("g0", vec![]));
        fake.borrow_mut().writes.insert("g0", vec![(0x08, 1)]);
        held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
        held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: g0", "q2: c1", "q1: g1", "q2: c2", "q1: g2"]);
        assert!(held.blocked(&|_, _| Some(0)).is_empty());
    }

    /// Order within a queue never changes: a later segment whose waits hold
    /// does not pass a held one.
    #[test]
    fn a_queue_keeps_its_order() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: first second"]);
    }

    /// A Signal behind held work is delivered after it: the title's fence
    /// (and its memory) does not move before the work ran.
    #[test]
    fn a_signal_waits_for_the_work_before_it() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("work", vec![ge(0x100, 1)]));
        held.push(2, Item::Signal(5, 3));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().fences.get(&5), None, "not signalled yet");
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: work", "signal 5 3", "q2: after"]);
    }

    #[test]
    fn a_fence_wait_holds_its_queue() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::FenceWait(5, 2));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        held.push(1, Item::Signal(5, 2));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["signal 5 2", "q2: after"]);
    }

    /// The frame ends with work held: it stays held (and is reported), and
    /// the next frame's write releases it.
    #[test]
    fn work_held_at_the_frames_end_stays_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("late", vec![ge(0x100, 2)]));
        held.push(2, Item::Signal(5, 1));
        pump(&mut held, &fake);
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        let blocked = held.blocked(&read);
        assert_eq!(blocked.len(), 1);
        assert_eq!((blocked[0].0, blocked[0].1, blocked[0].3.clone()), (2, 2, vec![ge(0x100, 2)]));
        fake.borrow_mut().memory.insert(0x100, 2);
        let p = pump(&mut held, &fake);
        assert_eq!(p.waited.len(), 1);
        assert_eq!(fake.borrow().log, ["q2: late", "signal 5 1"]);
    }

    #[test]
    fn unknown_comparisons_are_counted_and_do_not_hold_work() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        let odd = ValueWait { address: 0x100, bytes: 4, comparison: 12, reference: 1, mask: 0xffff_ffff };
        held.push(2, Item::Segment("odd", vec![odd]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.segments, p.unknown), (1, 1));
    }

    #[test]
    fn the_valve_releases_only_old_heads() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("stuck", vec![ge(0x100, 1)]));
        assert!(held.force_older_than(Duration::from_secs(60)).is_empty());
        let forced = held.force_older_than(Duration::ZERO);
        assert_eq!(forced, [(2, vec![ge(0x100, 1)])]);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: stuck"]);
    }

    #[test]
    fn flush_each_segment_makes_one_piece_per_segment() {
        let mut held = Held::new();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Segment("b", vec![]));
        held.push(1, Item::Segment("c", vec![]));
        let pieces = RefCell::new(Vec::new());
        let mut run = |_, segs: Vec<&'static str>| pieces.borrow_mut().push(segs);
        let mut signal = |_, _| true;
        let p = held.pump(&mut World {
            read: &|_, _| None,
            fence: &|_| 0,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: true,
            max_pieces: None,
        });
        assert_eq!(p.pieces, 3);
        assert_eq!(*pieces.borrow(), [vec!["a"], vec!["b"], vec!["c"]]);
    }

    #[test]
    fn max_pieces_stops_after_one_execute() {
        let mut held = Held::new();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Segment("b", vec![]));
        let pieces = RefCell::new(Vec::new());
        let mut run = |_, segs: Vec<&'static str>| pieces.borrow_mut().push(segs);
        let mut signal = |_, _| true;
        let p = held.pump(&mut World {
            read: &|_, _| None,
            fence: &|_| 0,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: true,
            max_pieces: Some(1),
        });
        assert_eq!(p.pieces, 1);
        assert_eq!(*pieces.borrow(), [vec!["a"]]);
        assert!(held.holds_work(1));
        let p = held.pump(&mut World {
            read: &|_, _| None,
            fence: &|_| 0,
            run: &mut run,
            signal: &mut signal,
            flush_each_segment: true,
            max_pieces: Some(1),
        });
        assert_eq!(p.pieces, 1);
        assert_eq!(*pieces.borrow(), [vec!["a"], vec!["b"]]);
        assert!(held.is_empty());
    }

    #[test]
    fn take_promotable_fence_waits_pops_only_matching_heads() {
        let mut held = Held::<()>::new();
        held.push(1, Item::FenceWait(10, 3));
        held.push(1, Item::FenceWait(11, 1));
        held.push(2, Item::FenceWait(20, 5));
        let mut taken = held.take_promotable_fence_waits(|token, _| token == 10 || token == 20);
        taken.sort_unstable();
        assert_eq!(taken, [(1, 10, 3), (2, 20, 5)]);
        assert!(held.holds_work(1));
        assert!(!held.holds_work(2));
        assert_eq!(held.head_kind(1), Some("fence_wait"));
    }

    #[test]
    fn take_promotable_segment_waits_clears_waits_without_dropping_the_segment() {
        let eq = ValueWait {
            address: 0x100,
            bytes: 4,
            comparison: 3,
            reference: 7,
            mask: u64::MAX,
        };
        let mut held = Held::new();
        held.push(3, Item::Segment("frame", vec![eq.clone()]));
        held.push(3, Item::Signal(1, 1));
        let taken = held.take_promotable_segment_waits(|waits| {
            (waits.len() == 1 && waits[0].address == 0x100).then_some(42u32)
        });
        assert_eq!(taken, [(3, 42)]);
        let fake = RefCell::new(Fake::default());
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q3: frame", "signal 1 1"]);
    }
}
