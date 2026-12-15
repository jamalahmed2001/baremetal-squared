use super::{Bin, Lower, V, pred};
use crate::emit::bitcode::Rmw;

impl Lower<'_> {
    /// Builds the original LDS index and, when enabled, the predicate for using it.
    pub(super) fn lds_word(&mut self, base: V, offset: Option<u32>) -> (V, Option<V>) {
        let c = self.cur;
        let needs_check = self.lds_bounds
            && self.s.m.int_value(base).is_none_or(|v| {
                (v as u32).wrapping_add(offset.unwrap_or(0)) / 4 >= self.s.lds_dwords
            });
        let at = match offset {
            Some(offset) => {
                let offset = self.s.m.i32(offset);
                self.s.m.bin(c, Bin::Add, base, offset)
            }
            None => base,
        };
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, at, two);
        let lds = self.s.lds();
        let ptr = self.s.m.element(c, lds, index);
        let inside = needs_check.then(|| {
            let count = self.s.m.i32(self.s.lds_dwords);
            self.s.m.cmp(c, pred::IULT, index, count)
        });
        (ptr, inside)
    }

    pub(super) fn read_lds(&mut self, base: V, offset: u32) -> V {
        self.read_lds_address(base, Some(offset))
    }

    pub(super) fn read_lds_address(&mut self, base: V, offset: Option<u32>) -> V {
        let (ptr, inside) = self.lds_word(base, offset);
        let guard = self.begin_guarded(inside);
        let value = self.s.m.load(self.cur, ptr);
        self.lds_read_result(guard, value)
    }

    pub(super) fn write_lds(&mut self, base: V, offset: Option<u32>, value: V) {
        let (ptr, inside) = self.lds_word(base, offset);
        let guard = self.begin_guarded(inside);
        self.s.m.store(self.cur, ptr, value);
        self.end_guarded(guard, &[]);
    }

    pub(super) fn atomic_lds_counter(&mut self, address: V, op: Rmw, count: V) -> V {
        let (ptr, inside) = self.lds_word(address, None);
        let guard = self.begin_guarded(inside);
        let value = self.s.m.atomic(self.cur, op, ptr, count);
        self.lds_read_result(guard, value)
    }

    pub(super) fn lds_read_result(&mut self, guard: Option<(usize, usize)>, value: V) -> V {
        if guard.is_none() {
            return value;
        }
        let zero = self.s.m.i32(0);
        self.end_guarded(guard, &[(value, zero)])[0]
    }
}
