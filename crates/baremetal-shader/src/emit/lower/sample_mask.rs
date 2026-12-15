use super::{Attr, Bin, Cast, Lower, SigElement, UserData, Val, Why, pred};
use crate::native::RootType;

impl Lower<'_> {
    /// Sample 0 of each pixel maps to one bit in row-major order in its 2×2 quad.
    pub(super) fn apply_quad_sample_mask(&mut self) -> Result<(), Why> {
        let row = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .max()
            .map_or(0, |r| r + 1);
        let position = self.s.inputs.iter().position(|e| e.kind == 3);
        let id = if let Some(id) = position {
            let e = &mut self.s.inputs[id];
            if e.col != 0 || e.cols < 2 || e.row.is_none() {
                e.row = Some(row);
                e.cols = (e.col + e.cols).max(2);
                e.col = 0;
            }
            id
        } else {
            self.s.inputs.push(SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(row),
                col: 0,
                cols: 2,
                usage: 0,
                half: false,
            });
            self.s.inputs.len() - 1
        };
        let (Val::I32(x), Val::I32(y)) = (self.load_input(id, 0), self.load_input(id, 1)) else {
            return Err("SV_Position for the quad sample mask");
        };
        let (entry, i32t, f32t) = (self.s.entry, self.s.t.i32, self.s.t.f32);
        let x = self.s.m.cast(entry, Cast::Bitcast, x, f32t);
        let y = self.s.m.cast(entry, Cast::Bitcast, y, f32t);
        let x = self.s.m.cast(entry, Cast::FpToUi, x, i32t);
        let y = self.s.m.cast(entry, Cast::FpToUi, y, i32t);
        let one = self.s.m.i32(1);
        let x = self.s.m.bin(entry, Bin::And, x, one);
        let y = self.s.m.bin(entry, Bin::And, y, one);
        let y = self.s.m.bin(entry, Bin::Shl, y, one);
        let lane = self.s.m.bin(entry, Bin::Or, x, y);
        let index = self
            .x
            .native
            .layout
            .iter()
            .map(|rp| u32::from(rp.user_data) + rp.sgprs)
            .max()
            .unwrap_or(0);
        let mask = self.user_at(UserData {
            index,
            slot: crate::emit::QUAD_SAMPLE_MASK,
            root: RootType::Constants,
            dword: 0,
        });
        let bit = self.s.m.bin(entry, Bin::LShr, mask, lane);
        let bit = self.s.m.bin(entry, Bin::And, bit, one);
        let zero = self.s.m.i32(0);
        let kill = self.s.m.cmp(entry, pred::EQ, bit, zero);
        self.s
            .op(entry, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        Ok(())
    }
}
