//! Work a queue holds back (decision 0007, "Queues wait on memory values").
//!
//! The console's lists wait on memory values (`Wait32BitValueX`,
//! `Wait64BitValueX`) that lists on other queues write at their end
//! (`Write32/64BitValueBottomOfPipeX`): the title's four compute
//! queues start each list with a wait for the frame's value of a word that
//! a graphics list writes, and some lists wait again after their first
//! commands. Our submissions run to completion when the title makes them,
//! so a queue here is a FIFO of what the title submitted to it: segments of
//! lists (a list is cut where it waits after commands, `crate::list`), its
//! Signals and its fence Waits, in their order. The head of a queue runs
//! once its waits hold; consecutive heads that may run go to the host GPU
//! together (a piece); after every piece the heads of all queues are tested
//! again until none can move. Order within a queue never changes, only the
//! interleaving across queues.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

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
pub(crate) enum Item<S> {
    /// A list segment and the waits at its start.
    Segment(S, Vec<ValueWait>),
    /// A fence Signal: the fence and its value.
    Signal(usize, u64),
    /// A fence Wait: until the fence reaches the value.
    FenceWait(usize, u64),
}

/// What holds a queue's head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HoldKind {
    /// A segment's waits on memory values: those that did not hold when it was found held (all
    /// of them in a release or a break).
    Value(Vec<ValueWait>),
    /// A fence Wait: its token and the value it waits for.
    Fence { token: usize, value: u64 },
    /// A Signal or ordered action the caller could not queue yet (retried, never broken).
    Action { token: usize },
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
    /// Heads found held for the first time in this pump: their queue and what holds them.
    pub(crate) held: Vec<(usize, HoldKind)>,
    /// Heads that had been held and went on in this pump: their queue, what held them and for
    /// how long (from when they were first found held).
    pub(crate) released: Vec<(usize, HoldKind, Duration)>,
}

/// A queue head held at least as long as a limit ([`Held::break_held_longer_than`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Hold {
    pub(crate) queue: usize,
    /// Items the queue holds, the head included.
    pub(crate) items: usize,
    /// How long the head has been held, from when it was first found held.
    pub(crate) held_for: Duration,
    pub(crate) kind: HoldKind,
}

/// Records a Signal or fence-Wait head found held for the first time, or released.
fn note(done: &mut Pumped, queue: usize, held_since: &mut Option<Instant>, ok: bool, kind: HoldKind) {
    match (ok, *held_since) {
        (false, None) => {
            *held_since = Some(Instant::now());
            done.held.push((queue, kind));
        }
        (true, Some(at)) => done.released.push((queue, kind, at.elapsed())),
        _ => {}
    }
}

/// Every queue's held work.
pub(crate) struct Held<S> {
    queues: Vec<(usize, Fifo<S>)>,
}

/// A queue's items, each with when it was pushed and when it was first found
/// held at the head (`None` while fresh: whether it waited is decided by its
/// first test).
type Fifo<S> = VecDeque<(Item<S>, Instant, Option<Instant>)>;

impl<S> Default for Held<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Held<S> {
    pub(crate) const fn new() -> Self {
        Held { queues: Vec::new() }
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
}

/// What a coalesced pump needs from the outside world: attaches trailing same-queue fence signals
/// directly to the preceding segment piece so `ExecuteCommandLists` + `Queue::Signal` submits ONE
/// command buffer instead of two (eliminating empty fence-only command buffers and cross-CB stalls).
pub(crate) struct CoalescedWorld<'a, S> {
    /// A memory value (address, bytes).
    pub(crate) read: &'a dyn Fn(u64, u8) -> Option<u64>,
    /// A fence's value.
    pub(crate) fence: &'a dyn Fn(usize) -> u64,
    /// Whether `Signal(token, _)` can be attached to the preceding `run` on `queue` (same-queue
    /// GPU fence signal, not a Present or Unmade action).
    pub(crate) can_attach_signal: &'a dyn Fn(usize, usize) -> bool,
    /// Runs a piece with any attached trailing same-queue signal tokens; returns true if the
    /// submission succeeded (and attached signals were encoded/consumed).
    pub(crate) run: &'a mut dyn FnMut(usize, Vec<S>, &[usize]) -> bool,
    /// Attempts a standalone signal or ordered action; false leaves it at the FIFO head for retry.
    pub(crate) signal: &'a mut dyn FnMut(usize, u64) -> bool,
}

impl<S> Held<S> {
    /// Appends `item` to `queue`'s FIFO, marked fresh: whether it waited is
    /// decided by its first test.
    pub(crate) fn push(&mut self, queue: usize, item: Item<S>) {
        let now = Instant::now();
        match self.queues.iter_mut().find(|(q, _)| *q == queue) {
            Some((_, items)) => items.push_back((item, now, None)),
            None => self.queues.push((queue, VecDeque::from([(item, now, None)]))),
        }
    }

    /// Runs every queue's heads that may run, until none can.
    pub(crate) fn pump(&mut self, w: &mut World<S>) -> Pumped {
        let mut done = Pumped::default();
        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                let mut piece = Vec::new();
                loop {
                    let ready = match items.front_mut() {
                        None => false,
                        Some((Item::Segment(_, waits), since, held_since)) => {
                            let mut unmet = Vec::new();
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) => unmet.push(*wait),
                                    None => done.unknown += 1,
                                }
                            }
                            let ok = unmet.is_empty();
                            if !ok {
                                if held_since.is_none() {
                                    *held_since = Some(Instant::now());
                                    done.held.push((*queue, HoldKind::Value(unmet)));
                                }
                            } else if let Some(at) = held_since {
                                done.waited.push((*queue, since.elapsed()));
                                done.released.push((*queue, HoldKind::Value(waits.clone()), at.elapsed()));
                            }
                            ok
                        }
                        // A Signal or Wait keeps its place: the piece before
                        // it runs first.
                        Some((Item::Signal(token, value), _, held_since)) => {
                            if !piece.is_empty() {
                                (w.run)(*queue, std::mem::take(&mut piece));
                                done.pieces += 1;
                            }
                            let ok = (w.signal)(*token, *value);
                            note(&mut done, *queue, held_since, ok, HoldKind::Action { token: *token });
                            ok
                        }
                        Some((Item::FenceWait(fence, value), _, held_since)) => {
                            let ok = (w.fence)(*fence) >= *value;
                            note(&mut done, *queue, held_since, ok, HoldKind::Fence { token: *fence, value: *value });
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
                        }
                        Some(Item::FenceWait(token, _)) => done.retired_waits.push(token),
                        Some(Item::Signal(..)) | None => {}
                    }
                }
                if !piece.is_empty() {
                    (w.run)(*queue, piece);
                    done.pieces += 1;
                }
            }
            if !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// Like [`Self::pump`], but attaches consecutive trailing same-queue fence signals directly
    /// onto the preceding segment piece's submission (and batches consecutive standalone fence
    /// signals on the same queue) so each `ExecuteCommandLists + Signal` emits one command buffer.
    pub(crate) fn pump_coalesced(&mut self, w: &mut CoalescedWorld<S>) -> Pumped {
        let mut done = Pumped::default();
        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                let mut piece = Vec::new();
                let mut attached: Vec<(usize, u64, Instant, Option<Instant>)> = Vec::new();
                loop {
                    // Flush current piece + attached signals before starting a new segment after
                    // signals so signals stay ordered between earlier and later segments.
                    if !attached.is_empty()
                        && !matches!(
                            items.front(),
                            Some((Item::Signal(tok, _), ..)) if (w.can_attach_signal)(*queue, *tok)
                        )
                    {
                        let tokens: Vec<usize> = attached.iter().map(|&(t, ..)| t).collect();
                        let ok = (w.run)(*queue, std::mem::take(&mut piece), &tokens);
                        done.pieces += 1;
                        if ok {
                            for (tok, _, _, mut held_since) in attached.drain(..) {
                                note(&mut done, *queue, &mut held_since, true, HoldKind::Action { token: tok });
                            }
                        } else {
                            for (tok, val, since, mut held_since) in attached.drain(..).rev() {
                                note(&mut done, *queue, &mut held_since, false, HoldKind::Action { token: tok });
                                items.push_front((Item::Signal(tok, val), since, held_since));
                            }
                            break;
                        }
                    }
                    let ready = match items.front_mut() {
                        None => false,
                        Some((Item::Segment(_, waits), since, held_since)) => {
                            let mut unmet = Vec::new();
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) => unmet.push(*wait),
                                    None => done.unknown += 1,
                                }
                            }
                            let ok = unmet.is_empty();
                            if !ok {
                                if held_since.is_none() {
                                    *held_since = Some(Instant::now());
                                    done.held.push((*queue, HoldKind::Value(unmet)));
                                }
                            } else if let Some(at) = held_since {
                                done.waited.push((*queue, since.elapsed()));
                                done.released.push((*queue, HoldKind::Value(waits.clone()), at.elapsed()));
                            }
                            ok
                        }
                        Some((Item::Signal(token, value), _, held_since)) => {
                            if (w.can_attach_signal)(*queue, *token) {
                                true
                            } else {
                                if !piece.is_empty() {
                                    let _ = (w.run)(*queue, std::mem::take(&mut piece), &[]);
                                    done.pieces += 1;
                                }
                                let ok = (w.signal)(*token, *value);
                                note(&mut done, *queue, held_since, ok, HoldKind::Action { token: *token });
                                ok
                            }
                        }
                        Some((Item::FenceWait(fence, value), _, held_since)) => {
                            let ok = (w.fence)(*fence) >= *value;
                            note(&mut done, *queue, held_since, ok, HoldKind::Fence { token: *fence, value: *value });
                            ok
                        }
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match items.pop_front() {
                        Some((Item::Segment(s, _), ..)) => {
                            piece.push(s);
                            done.segments += 1;
                        }
                        Some((Item::FenceWait(token, _), ..)) => done.retired_waits.push(token),
                        Some((Item::Signal(tok, val), since, held_since)) => {
                            if (w.can_attach_signal)(*queue, tok) {
                                attached.push((tok, val, since, held_since));
                            }
                        }
                        None => {}
                    }
                }
                if !piece.is_empty() || !attached.is_empty() {
                    let tokens: Vec<usize> = attached.iter().map(|&(t, ..)| t).collect();
                    let ok = (w.run)(*queue, piece, &tokens);
                    done.pieces += 1;
                    if ok {
                        for (tok, _, _, mut held_since) in attached.drain(..) {
                            note(&mut done, *queue, &mut held_since, true, HoldKind::Action { token: tok });
                        }
                    } else {
                        for (tok, val, since, mut held_since) in attached.drain(..).rev() {
                            note(&mut done, *queue, &mut held_since, false, HoldKind::Action { token: tok });
                            items.push_front((Item::Signal(tok, val), since, held_since));
                        }
                    }
                }
            }
            if !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// Every queue head that has been found held, with how long and what holds it (a segment's
    /// waits that do not hold now).
    pub(crate) fn holds(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<Hold> {
        self.queues
            .iter()
            .filter_map(|(queue, items)| {
                let (head, _, held_since) = items.front()?;
                let at = (*held_since)?;
                let kind = match head {
                    Item::Segment(_, waits) => {
                        HoldKind::Value(waits.iter().filter(|w| w.holds(read) == Some(false)).copied().collect())
                    }
                    Item::Signal(token, _) => HoldKind::Action { token: *token },
                    Item::FenceWait(token, value) => HoldKind::Fence { token: *token, value: *value },
                };
                Some(Hold { queue: *queue, items: items.len(), held_for: at.elapsed(), kind })
            })
            .collect()
    }

    /// Breaks every queue head held at least `limit` (from when it was first found held, not
    /// when it was pushed): a segment loses its waits and runs at the next pump; a fence Wait is
    /// popped, its token returned in the hold for the caller to retire. A Signal or ordered
    /// action is never broken (it is retried: dropping it would lose a signal).
    // shortcut: host policy, not console behaviour. A last resort against a wait nothing will
    // satisfy (a GPU that stopped reporting, a write we lost), which holds the title's fences
    // until its watchdog ends the run (#10); the caller logs every break as an error.
    pub(crate) fn break_held_longer_than(&mut self, limit: Duration) -> Vec<Hold> {
        self.break_held_at(Instant::now(), limit)
    }

    fn break_held_at(&mut self, now: Instant, limit: Duration) -> Vec<Hold> {
        let mut broken = Vec::new();
        for (queue, items) in &mut self.queues {
            let n = items.len();
            let Some((head, _, Some(at))) = items.front_mut() else { continue };
            let held_for = now.saturating_duration_since(*at);
            if held_for < limit {
                continue;
            }
            let kind = match head {
                Item::Segment(_, waits) => HoldKind::Value(std::mem::take(waits)),
                Item::FenceWait(token, value) => HoldKind::Fence { token: *token, value: *value },
                Item::Signal(..) => continue,
            };
            if matches!(kind, HoldKind::Fence { .. }) {
                items.pop_front();
            }
            broken.push(Hold { queue: *queue, items: n, held_for, kind });
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        broken
    }

    /// The queues still holding work (the Windows path's report; the native path uses
    /// [`Self::holds`]): (queue, items, how long the head
    /// waited, the head's waits that do not hold).
    #[cfg(test)]
    pub(crate) fn blocked(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<(usize, usize, Duration, Vec<ValueWait>)> {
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
    }

    /// Memory-value waits and ordered actions can progress without a Metal completion.
    #[cfg(target_os = "macos")]
    pub(crate) fn has_polling_head(&self) -> bool {
        self.queues.iter().any(|(_, items)| {
            items.front().is_some_and(|(item, _, _)| !matches!(item, Item::FenceWait(..)))
        })
    }

    /// True only when a queue head is actually blocked on a GPU memory `ValueWait`
    /// (`Item::Segment(_, waits)` with `!waits.is_empty()`), which requires buffered
    /// `OpenBatch` `BlitOp::Fill` (`WriteValue`) writes to be committed to become visible.
    #[cfg(target_os = "macos")]
    pub(crate) fn has_value_wait_head(&self) -> bool {
        self.queues.iter().any(|(_, items)| {
            matches!(items.front(), Some((Item::Segment(_, waits), _, _)) if !waits.is_empty())
        })
    }

    /// Returns every non-empty queue head's `(token, target)` ONLY when every non-empty queue
    /// head is a pure [`Item::FenceWait`]. Returns `None` when empty or when any queue head is a
    /// `Segment` (`ValueWait`), `Signal`, or `Present` (fail-closed: caller must take `TITLE`).
    #[cfg(target_os = "macos")]
    pub(crate) fn pure_fence_wait_heads(&self) -> Option<Vec<(usize, u64)>> {
        if self.queues.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(self.queues.len());
        for (_, items) in &self.queues {
            let Some((item, _, _)) = items.front() else {
                continue;
            };
            match *item {
                Item::FenceWait(token, value) => out.push((token, value)),
                _ => return None,
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// Whether no queue holds anything.
    pub(crate) fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// The segments held, on every queue.
    pub(crate) fn segments(&self) -> impl Iterator<Item = &S> {
        self.queues.iter().flat_map(|(_, items)| items.iter()).filter_map(|(item, ..)| match item {
            Item::Segment(s, _) => Some(s),
            _ => None,
        })
    }

    /// Whether `queue` holds anything.
    pub(crate) fn holds_work(&self, queue: usize) -> bool {
        self.queues.iter().any(|(q, items)| *q == queue && !items.is_empty())
    }

    /// Releases work held longer than `limit` at the heads of blocked
    /// queues, as if its waits held: the count of segments forced.
    // shortcut: a safety valve against waits nothing will satisfy (a write
    // we do not emulate), which would hold the title's fences back until
    // its 30 s watchdog ends the run; remove once runs show it never fires.
    #[cfg(test)]
    pub(crate) fn force_older_than(&mut self, limit: Duration) -> Vec<(usize, Vec<ValueWait>)> {
        let mut forced = Vec::new();
        for (q, items) in &mut self.queues {
            if let Some((Item::Segment(_, waits), since, _)) = items.front_mut()
                && since.elapsed() >= limit
            {
                forced.push((*q, std::mem::take(waits)));
            }
        }
        forced
    }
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
        held.pump(&mut World { read: &read, fence: &fence, run: &mut run, signal: &mut signal })
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn only_a_head_that_can_progress_without_a_fence_needs_short_polling() {
        let mut held = Held::new();
        assert!(!held.has_polling_head());
        held.push(1, Item::FenceWait(1, 5));
        held.push(1, Item::Segment((), Vec::new()));
        assert!(!held.has_polling_head(), "the segment waits behind the fence");
        held.push(2, Item::Signal(10, 0));
        assert!(held.has_polling_head(), "an ordered action can retry without GPU completion");
        assert!(!held.has_value_wait_head(), "Signal/Action is not a GPU memory ValueWait");
        held.push(3, Item::Segment((), Vec::new()));
        assert!(!held.has_value_wait_head(), "ready Segment without waits is not a ValueWait");
        held.push(4, Item::Segment((), vec![ValueWait {
            address: 0x1000,
            bytes: 4,
            mask: u64::MAX,
            reference: 1,
            comparison: EQUAL,
        }]));
        assert!(held.has_value_wait_head(), "Segment with ValueWait must report true");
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
        let mut world = World { read: &|_, _| None, fence: &|_| 0, run: &mut run, signal: &mut signal };
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["render", "independent"]);
        ready.set(true);
        held.pump(&mut world);
        assert_eq!(*log.borrow(), ["render", "independent", "present", "after present"]);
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
        let mut world = World { read: &|_, _| None, fence: &fence, run: &mut run, signal: &mut signal };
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
        });
        assert_eq!((p.pieces, p.segments, p.unknown), (0, 0, 0));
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

    /// `BAREMETAL_TRACE_HOLD`'s events: a head is reported held once, however many pumps find it
    /// held, and released once, with what held it.
    #[test]
    fn pumped_reports_each_hold_and_release_once() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("value", vec![ge(0x100, 1), ge(0x200, 0)]));
        held.push(3, Item::FenceWait(9, 4));
        let p = pump(&mut held, &fake);
        assert_eq!(p.held, [(2, HoldKind::Value(vec![ge(0x100, 1)])), (3, HoldKind::Fence { token: 9, value: 4 })]);
        assert!(p.released.is_empty());
        let p = pump(&mut held, &fake);
        assert!(p.held.is_empty() && p.released.is_empty(), "still held: nothing new to report");
        fake.borrow_mut().memory.insert(0x100, 1);
        fake.borrow_mut().fences.insert(9, 4);
        let p = pump(&mut held, &fake);
        let released: Vec<_> = p.released.iter().map(|(q, k, _)| (*q, k.clone())).collect();
        assert_eq!(released, [(2, HoldKind::Value(vec![ge(0x100, 1), ge(0x200, 0)])), (3, HoldKind::Fence { token: 9, value: 4 })]);
        assert!(p.held.is_empty());
        assert!(held.is_empty());
    }

    /// A head that ran at once is never reported: only waits that held something are.
    #[test]
    fn a_head_that_runs_at_once_reports_no_hold() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("free", vec![ge(0x100, 0)]));
        held.push(2, Item::Signal(5, 1));
        let p = pump(&mut held, &fake);
        assert!(p.held.is_empty() && p.released.is_empty(), "{p:?}");
    }

    /// The break times a head from when it was found held, not from when it was pushed: work
    /// queued long ago behind other held work is not broken the moment it reaches the head.
    #[test]
    fn a_head_queued_behind_others_is_timed_from_when_it_is_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![ge(0x200, 1)]));
        // Both were pushed a minute ago.
        let long_ago = Instant::now() - Duration::from_secs(60);
        for (_, items) in &mut held.queues {
            for (_, pushed, _) in items.iter_mut() {
                *pushed = long_ago;
            }
        }
        pump(&mut held, &fake);
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: first"]);
        let limit = Duration::from_secs(20);
        assert!(held.break_held_at(Instant::now(), limit).is_empty(), "\"second\" was only just found held");
        let later = Instant::now() + limit;
        let broken = held.break_held_at(later, limit);
        assert_eq!(broken.len(), 1);
        assert_eq!((broken[0].queue, broken[0].items, broken[0].kind.clone()), (2, 1, HoldKind::Value(vec![ge(0x200, 1)])));
        assert!(broken[0].held_for >= limit);
    }

    /// A broken value wait runs at the next pump; a broken fence wait is popped and the work
    /// behind it runs. A Signal the caller could not queue is never broken.
    #[test]
    fn the_break_releases_an_old_value_wait_and_an_old_fence_wait() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("value", vec![ge(0x100, 1)]));
        held.push(3, Item::FenceWait(9, 4));
        held.push(3, Item::Segment("after fence", vec![]));
        held.push(4, Item::Signal(7, 1));
        assert!(held.break_held_at(Instant::now() + Duration::from_secs(60), Duration::ZERO).is_empty(), "nothing found held yet");
        let read = |_: u64, _: u8| Some(0);
        let mut run = |q: usize, segments: Vec<&'static str>| fake.borrow_mut().log.push(format!("q{q}: {}", segments.join(" ")));
        let mut refuse = |_, _| false;
        held.pump(&mut World { read: &read, fence: &|_| 0, run: &mut run, signal: &mut refuse });
        let broken = held.break_held_at(Instant::now() + Duration::from_secs(21), Duration::from_secs(20));
        let kinds: Vec<_> = broken.iter().map(|b| (b.queue, b.kind.clone())).collect();
        assert_eq!(kinds, [(2, HoldKind::Value(vec![ge(0x100, 1)])), (3, HoldKind::Fence { token: 9, value: 4 })]);
        let p = held.pump(&mut World { read: &read, fence: &|_| 0, run: &mut run, signal: &mut refuse });
        assert_eq!(fake.borrow().log, ["q2: value", "q3: after fence"]);
        assert!(p.retired_waits.is_empty(), "the broken fence wait was handed back by the break, not retired by the pump");
        assert!(held.holds_work(4) && !held.holds_work(2) && !held.holds_work(3), "the signal stays held for retry");
    }
}
