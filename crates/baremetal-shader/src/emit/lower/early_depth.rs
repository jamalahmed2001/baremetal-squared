//! Translate the console's explicit depth-before-shader declaration to a DXIL entry flag.

use super::*;

const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
const COVERAGE_INPUT: u32 = 1 << 14;
const DEPTH_STENCIL_OR_MASK_EXPORT: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8);

impl Lower<'_> {
    pub(super) fn set_early_depth(&mut self) {
        let StageIo::Ps {
            db_shader_control,
            input_addr,
            ..
        } = self.x.native.io
        else {
            return;
        };
        // Early tests can change the value of the coverage input. Depth, stencil, and coverage
        // exports are incompatible with forced early tests. Keep ROV shaders on their own path.
        if self.guessed
            || !self.s.pixel
            || !shader_opt::on(shader_opt::EARLY_DEPTH)
            || db_shader_control & DEPTH_BEFORE_SHADER == 0
            || db_shader_control & DEPTH_STENCIL_OR_MASK_EXPORT != 0
            || input_addr & COVERAGE_INPUT != 0
            || self.s.flags & flags::ROVS != 0
            || self
                .s
                .outputs
                .iter()
                .any(|o| matches!(o.kind, 14 | 17..=20))
        {
            return;
        }
        self.s.flags |= flags::FORCE_EARLY_DEPTH_STENCIL;
    }
}
