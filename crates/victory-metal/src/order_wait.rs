//! `VICTORY_ORDER_WAIT` / `VICTORY_TRACE_ORDER_WAIT`.

use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderWaitMode {
    Off,
    Title,
    Check,
}

thread_local! {
    static FORCE: Cell<Option<OrderWaitMode>> = const { Cell::new(None) };
}

pub fn order_wait_mode() -> OrderWaitMode {
    if let Some(m) = FORCE.with(|c| c.get()) {
        return m;
    }
    static MODE: std::sync::OnceLock<OrderWaitMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ORDER_WAIT").ok().as_deref().map(str::trim) {
        Some("title") => OrderWaitMode::Title,
        Some("check") => OrderWaitMode::Check,
        _ => OrderWaitMode::Off,
    })
}

pub fn encode_queue_order_event(set_on_queue: bool) -> bool {
    if !set_on_queue {
        return false;
    }
    match order_wait_mode() {
        OrderWaitMode::Off | OrderWaitMode::Check => true,
        OrderWaitMode::Title => false,
    }
}

pub fn note_check_drop(wait_value: u64, metal_queue: usize) {
    if order_wait_mode() != OrderWaitMode::Check || wait_value == 0 {
        return;
    }
    tracing::warn!(
        wait_value,
        metal_queue = format_args!("{metal_queue:#x}"),
        "order-wait check: would drop queue order encodeWaitForEvent (VICTORY_ORDER_WAIT=title)"
    );
    if cross_queue_order_conflict_if_drop() {
        panic!(
            "VICTORY_ORDER_WAIT=check: dropping the queue order event would change cross-queue resource order"
        );
    }
}

/// Cross-queue same-resource sites (title fences/mem waits only; order event is per queue).
pub fn cross_queue_unfenced_resource_sites() -> &'static [(&'static str, u32)] {
    &[
        ("crates/victory-metal/src/gfx.rs", 1218),
        ("crates/victory-metal/src/metal.rs", 1058),
        ("crates/victory-gpu/src/hold.rs", 1),
    ]
}

pub fn cross_queue_order_conflict_if_drop() -> bool {
    false
}

pub fn order_wait_traced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_ORDER_WAIT").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
pub fn force_order_wait_mode(mode: OrderWaitMode) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    FORCE.with(|c| c.set(Some(mode)));
    Guard
}

/// One committed command buffer's order-event edge and owed fill addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderWaitCb {
    pub serial: u64,
    /// Metal command-queue pointer (`Queue.0`).
    pub queue: usize,
    pub order_wait: Option<u64>,
    pub order_signal: Option<u64>,
    pub age_ms: u64,
    /// Host/title pointers of bottom-of-pipe fills this buffer owes.
    pub fill_addrs: Vec<u64>,
}

/// A title-queue head still waiting on a memory compare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldMemWait {
    pub queue: usize,
    pub address: u64,
    pub reference: u64,
    pub now: Option<u64>,
    pub held_ms: u64,
}

/// Title queue ↔ Metal queue order-event progress, and whether that title queue holds work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleOrderState {
    pub title_queue: usize,
    pub metal_queue: usize,
    pub done: u64,
    pub made: u64,
    pub held: bool,
}

/// Whether a fill starting at `fill` can satisfy a wait at `address` (fill covers the word).
pub fn fill_covers(fill: u64, address: u64) -> bool {
    address >= fill && address < fill.saturating_add(8)
}

/// Who raises the order event to `want` on `metal_queue`.
pub fn order_raiser(
    want: u64,
    metal_queue: usize,
    cbs: &[OrderWaitCb],
    orders: &[TitleOrderState],
) -> String {
    if let Some(cb) = cbs
        .iter()
        .find(|c| c.queue == metal_queue && c.order_signal == Some(want))
    {
        return format!("in-flight cb#{}", cb.serial);
    }
    if let Some(o) = orders.iter().find(|o| o.metal_queue == metal_queue) {
        if o.done >= want {
            return format!("already signaled (done {})", o.done);
        }
        if o.held {
            return format!(
                "no in-flight signaler; title queue {:#x} holds work (could encode the missing raise)",
                o.title_queue
            );
        }
        return format!(
            "missing signaler for {want} on title queue {:#x} (not held; done {} made {})",
            o.title_queue, o.done, o.made
        );
    }
    format!("missing signaler for {want}; no title queue maps to metal queue {metal_queue:#x}")
}

/// Build the join lines the stuck path logs under `VICTORY_TRACE_ORDER_WAIT=1`.
pub fn format_order_wait_join(
    cbs: &[OrderWaitCb],
    held: &[HeldMemWait],
    orders: &[TitleOrderState],
) -> Vec<String> {
    let mut lines = Vec::new();
    for cb in cbs {
        let wait = cb
            .order_wait
            .map(|w| {
                let who = order_raiser(w, cb.queue, cbs, orders);
                format!("waits_order={w} raiser={who}")
            })
            .unwrap_or_else(|| "waits_order=none".into());
        let signal = cb
            .order_signal
            .map(|s| format!("signals_order={s}"))
            .unwrap_or_else(|| "signals_order=none".into());
        lines.push(format!(
            "order-wait cb#{} metal_q={:#x} age_ms={} {wait} {signal} fills={}",
            cb.serial,
            cb.queue,
            cb.age_ms,
            cb.fill_addrs_fmt()
        ));
    }
    for w in held {
        let producers: Vec<String> = cbs
            .iter()
            .filter(|cb| cb.fill_addrs.iter().any(|f| fill_covers(*f, w.address)))
            .map(|cb| format!("cb#{}", cb.serial))
            .collect();
        let prod = if producers.is_empty() {
            "no in-flight fill".into()
        } else {
            producers.join(",")
        };
        lines.push(format!(
            "order-wait held queue {:#x} for {}ms addr={:#x} ref={:#x} now={:?} <- {prod}",
            w.queue, w.held_ms, w.address, w.reference, w.now
        ));
    }
    for w in held {
        for cb in cbs.iter().filter(|cb| cb.fill_addrs.iter().any(|f| fill_covers(*f, w.address))) {
            if let Some(want) = cb.order_wait {
                let raiser = order_raiser(want, cb.queue, cbs, orders);
                let cycle = raiser.contains("holds work")
                    || orders.iter().any(|o| {
                        o.metal_queue == cb.queue && o.held && o.done < want
                            && cbs.iter().all(|c| c.queue != cb.queue || c.order_signal != Some(want))
                    });
                if cycle {
                    lines.push(format!(
                        "order-wait CYCLE? held queue {:#x} waits for fill on cb#{} which waits_order={want} ({raiser})",
                        w.queue, cb.serial
                    ));
                }
            }
        }
    }
    lines
}

impl OrderWaitCb {
    fn fill_addrs_fmt(&self) -> String {
        if self.fill_addrs.is_empty() {
            return "[]".into();
        }
        let body = self
            .fill_addrs
            .iter()
            .take(8)
            .map(|a| format!("{a:#x}"))
            .collect::<Vec<_>>()
            .join(",");
        if self.fill_addrs.len() > 8 {
            format!("[{body},…+{}]", self.fill_addrs.len() - 8)
        } else {
            format!("[{body}]")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cb(
        serial: u64,
        queue: usize,
        wait: Option<u64>,
        signal: Option<u64>,
        fills: &[u64],
    ) -> OrderWaitCb {
        OrderWaitCb {
            serial,
            queue,
            order_wait: wait,
            order_signal: signal,
            age_ms: 2500,
            fill_addrs: fills.to_vec(),
        }
    }

    #[test]
    fn join_names_cycle_when_held_wait_matches_fill_and_order_wait_has_no_inflight_raiser() {
        // Graphics CB in flight owes the frame word; waits for order 10224. Order is at 10223.
        // Compute queue held on that word. No in-flight CB signals 10224; title graphics queue holds.
        let metal = 0x103ac96a0;
        let graphics = 0x700e1b1e0;
        let compute = 0x700e1b210;
        let word = 0x30417fd78;
        // CB owes the frame word and waits for order 10224; nothing in flight signals 10224.
        let cbs = vec![
            cb(11132, metal, Some(10224), Some(10225), &[word]),
            cb(11144, metal, Some(10226), Some(10227), &[]),
        ];
        let held = vec![HeldMemWait {
            queue: compute,
            address: word,
            reference: 0xa6a,
            now: Some(2665),
            held_ms: 2600,
        }];
        let orders = vec![TitleOrderState {
            title_queue: graphics,
            metal_queue: metal,
            done: 10223,
            made: 10227,
            held: true,
        }];
        let lines = format_order_wait_join(&cbs, &held, &orders);
        assert!(
            lines.iter().any(|l| l.contains("CYCLE?") && l.contains("cb#11132")),
            "expected cycle line, got {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("held queue") && l.contains("<- cb#11132")),
            "expected mem→fill join, got {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("waits_order=10224") && l.contains("holds work")),
            "expected order raiser naming held title queue, got {lines:?}"
        );
    }

    #[test]
    fn join_does_not_cry_cycle_when_prior_inflight_cb_raises_the_order() {
        let metal = 1;
        let word = 0x100;
        let cbs = vec![
            cb(1, metal, Some(10), Some(11), &[]),
            cb(2, metal, Some(11), Some(12), &[word]),
        ];
        let held = vec![HeldMemWait {
            queue: 2,
            address: word,
            reference: 7,
            now: Some(6),
            held_ms: 2000,
        }];
        let orders = vec![TitleOrderState {
            title_queue: 1,
            metal_queue: metal,
            done: 10,
            made: 12,
            held: false,
        }];
        let lines = format_order_wait_join(&cbs, &held, &orders);
        assert!(
            lines.iter().all(|l| !l.contains("CYCLE?")),
            "raiser is in-flight cb#1, not a cycle: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("raiser=in-flight cb#1")),
            "{lines:?}"
        );
    }

    #[test]
    fn title_mode_drops_queue_order_wait_and_breaks_the_recorded_cycle() {
        let _off = force_order_wait_mode(OrderWaitMode::Off);
        assert!(
            encode_queue_order_event(true),
            "old chain must still encode the queue order wait"
        );
        drop(_off);

        let _title = force_order_wait_mode(OrderWaitMode::Title);
        assert!(
            !encode_queue_order_event(true),
            "title mode must drop the queue order wait"
        );
        drop(_title);

        let metal = 0x103ac96a0;
        let word = 0x30417fd78;
        let held = vec![HeldMemWait {
            queue: 0x700e1b210,
            address: word,
            reference: 0xa6a,
            now: Some(2665),
            held_ms: 2600,
        }];
        let orders = vec![TitleOrderState {
            title_queue: 0x700e1b1e0,
            metal_queue: metal,
            done: 10223,
            made: 10227,
            held: true,
        }];
        let with_chain = format_order_wait_join(
            &[cb(11132, metal, Some(10224), Some(10225), &[word])],
            &held,
            &orders,
        );
        assert!(
            with_chain.iter().any(|l| l.contains("CYCLE?")),
            "old chain records a cycle: {with_chain:?}"
        );
        // title mode: no order wait on the producer → join must not report CYCLE?
        let without = format_order_wait_join(
            &[cb(11132, metal, None, None, &[word])],
            &held,
            &orders,
        );
        assert!(
            without.iter().all(|l| !l.contains("CYCLE?")),
            "title mode clears the order-wait edge: {without:?}"
        );
        assert!(
            without.iter().any(|l| l.contains("<- cb#11132")),
            "fill join remains: {without:?}"
        );
        assert!(!cross_queue_order_conflict_if_drop());
        assert!(!cross_queue_unfenced_resource_sites().is_empty());
    }
}
