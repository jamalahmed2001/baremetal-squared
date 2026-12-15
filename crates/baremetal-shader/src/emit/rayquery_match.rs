//! Structural detector for side-effect-free RDNA2 BVH traversal loops
//! (`image_bvh_intersect_ray` / `image_bvh64_intersect_ray`) used by
//! `BAREMETAL_HW_RT=safe`.

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Program, Reg, Value};

/// A structurally matched inlined BVH traversal loop in an [`ir::Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BvhWalkSite {
    pub(crate) entry: usize,
    pub(crate) exit: usize,
    pub(crate) bvh_site: (usize, usize),
    pub(crate) wide: bool,
    pub(crate) extent: Value,
    pub(crate) origin: [Value; 3],
    pub(crate) dir: [Value; 3],
}

fn raw_mem_or_barrier(name: &str) -> bool {
    name.starts_with("buffer_store")
        || name.starts_with("global_store")
        || name.starts_with("flat_store")
        || name.starts_with("image_store")
        || name.starts_with("buffer_atomic")
        || name.starts_with("global_atomic")
        || name.starts_with("flat_atomic")
        || name.starts_with("buffer_load")
        || name.starts_with("global_load")
        || name.starts_with("flat_load")
        || name.starts_with("image_load")
        || name == "s_barrier"
}

/// Finds side-effect-free BVH traversal loops (visibility/shadow) in `program`.
pub(crate) fn find_bvh_walks(program: &Program) -> Vec<BvhWalkSite> {
    let nb = program.blocks.len();
    if nb == 0 {
        return Vec::new();
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, block) in program.blocks.iter().enumerate() {
        match block.exit {
            Exit::Jump(t) if t < nb => {
                succs[b].push(t);
                preds[t].push(b);
            }
            Exit::Branch {
                taken, not_taken, ..
            } => {
                if taken < nb {
                    succs[b].push(taken);
                    preds[taken].push(b);
                }
                if not_taken < nb && not_taken != taken {
                    succs[b].push(not_taken);
                    preds[not_taken].push(b);
                }
            }
            _ => {}
        }
    }
    let mut sites = Vec::new();
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name != "image_bvh64_intersect_ray" && name != "image_bvh_intersect_ray" {
                continue;
            }
            let wide = name == "image_bvh64_intersect_ray";
            let Fields::Image { addr, .. } = &inst.fields else {
                continue;
            };
            let mut regs = Vec::new();
            for a in addr {
                if let Operand::Vector { reg, dwords } = *a {
                    regs.extend((0..dwords).map(|k| reg + k));
                }
            }
            let first = 1 + usize::from(wide);
            if regs.len() < first + 7 {
                continue;
            }
            let val = |k: usize| inst.read(Reg::V(regs[first + k]));
            let (Some(extent), Some(ox), Some(oy), Some(oz), Some(dx), Some(dy), Some(dz)) =
                (val(0), val(1), val(2), val(3), val(4), val(5), val(6))
            else {
                continue;
            };
            let mut found_loop: Option<(usize, usize, Vec<bool>)> = None;
            for h in (0..=b).rev() {
                let back: Vec<usize> = preds[h].iter().copied().filter(|&u| u >= h).collect();
                if back.is_empty() {
                    continue;
                }
                let mut in_loop = vec![false; nb];
                in_loop[h] = true;
                let mut stack = back;
                while let Some(u) = stack.pop() {
                    if !in_loop[u] {
                        in_loop[u] = true;
                        for &p in &preds[u] {
                            if !in_loop[p] {
                                stack.push(p);
                            }
                        }
                    }
                }
                if !in_loop[b] {
                    continue;
                }
                let mut exit: Option<usize> = None;
                let mut single_exit = true;
                for u in 0..nb {
                    if !in_loop[u] {
                        continue;
                    }
                    for &s in &succs[u] {
                        if !in_loop[s] {
                            match exit {
                                None => exit = Some(s),
                                Some(prev) if prev == s => {}
                                Some(_) => {
                                    single_exit = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !single_exit {
                        break;
                    }
                }
                if let Some(ex) = exit.filter(|_| single_exit) {
                    found_loop = Some((h, ex, in_loop));
                    break;
                }
            }
            let Some((entry, exit, in_loop)) = found_loop else {
                continue;
            };
            let pure_walk = (0..nb).filter(|&u| in_loop[u]).all(|u| {
                program.blocks[u]
                    .insts
                    .iter()
                    .all(|ins| !raw_mem_or_barrier(ins.name()))
            });
            if !pure_walk {
                continue;
            }
            sites.push(BvhWalkSite {
                entry,
                exit,
                bvh_site: (b, i),
                wide,
                extent,
                origin: [ox, oy, oz],
                dir: [dx, dy, dz],
            });
        }
    }
    sites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Program;

    fn program_from_words(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 64).expect("ir")
    }

    fn s_mov(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0)
    }

    fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
    }

    /// Visibility/shadow loop: BVH intersect only (no raw buffer/global mem in the body).
    fn visibility_bvh_loop() -> Vec<u32> {
        const LITERAL: u8 = 255;
        let mut w = vec![
            s_mov(16, 0x80),
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ];
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        w.extend([0xF198_9F01, rest | 2]); // image_bvh_intersect_ray v[20:23], v2, s[12:15]
        w.extend([
            sop2(0x00, 16, 16, LITERAL),
            1,
            0xBF05_00FF,
            1,
        ]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF));
        w.push(0xBF81_0000);
        w
    }

    /// GI-style loop: BVH intersect then raw global_load of node/triangle metadata.
    fn gi_bvh_loop_with_global_load() -> Vec<u32> {
        const LITERAL: u8 = 255;
        let mut w = vec![
            s_mov(16, 0x80),
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ];
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        w.extend([0xF198_9F01, rest | 2]);
        w.extend([0x37 << 26 | 0x0E << 18 | 2 << 14 | 0, 1 | 4u32 << 24]); // global_load_dwordx4
        w.extend([
            sop2(0x00, 16, 16, LITERAL),
            1,
            0xBF05_00FF,
            1,
        ]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF));
        w.push(0xBF81_0000);
        w
    }

    #[test]
    fn rejects_empty_program() {
        let p = Program {
            blocks: Vec::new(),
            wave64: false,
            inputs: Vec::new(),
            thread_counts: false,
            vgprs: 0,
        };
        assert!(find_bvh_walks(&p).is_empty());
    }

    #[test]
    fn matches_clean_visibility_bvh_loop() {
        let p = program_from_words(&visibility_bvh_loop());
        let names: Vec<_> = p
            .blocks
            .iter()
            .map(|b| b.insts.iter().map(|i| i.name()).collect::<Vec<_>>())
            .collect();
        let sites = find_bvh_walks(&p);
        assert_eq!(sites.len(), 1, "clean visibility loop must match: {names:?}");
        assert!(!sites[0].wide);
    }

    #[test]
    fn rejects_gi_loop_with_raw_global_load() {
        let p = program_from_words(&gi_bvh_loop_with_global_load());
        let has_bvh = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name().starts_with("image_bvh"));
        assert!(has_bvh, "fixture must contain a BVH op");
        assert!(
            find_bvh_walks(&p).is_empty(),
            "GI loop with global_load from node pointer must be rejected"
        );
    }
}
