//! Freeze the host-written tables named by a packet's root arguments.

use super::{Access, Arguments, Buffer, OwnedPass, OwnedPassPacket, RootSpan, slab_slice, slab_slice_mut};
use crate::backend::{ComputeBackend, HeapRange, RootTable, RootTableLayout, STAGE_FIRST, STAGE_FRAGMENT};
use crate::encode_stats::Fallback;
use crate::metal::Metal;
use objc2_metal::MTLBuffer;
use baremetal_core::fast_hash::FxHashMap;
use std::ops::Range;

const MAX_COPIED_BYTES: usize = 4 * 1024 * 1024;
const MAX_ALLOCATED_BYTES: usize = 40 * 1024 * 1024;

struct Copies<'a> {
    metal: &'a Metal,
    buffers: &'a mut Vec<Buffer>,
    root_slab: &'a mut [u8],
    table_slab: &'a [RootTable],
    range_slab: &'a [HeapRange],
    res_slab: &'a mut [usize],
    copies: FxHashMap<(usize, RootTableLayout), usize>,
    bytes_left: usize,
    allocation_left: usize,
    compared: u64,
    differences: u64,
}

impl OwnedPassPacket {
    pub(in crate::gfx) fn freeze_root_tables(
        &mut self,
        metal: &Metal,
    ) -> Result<(u64, u64), Fallback> {
        if self.objects.table_slab.is_empty() {
            return Ok((0, 0));
        }
        let mut copies = Copies {
            metal,
            buffers: &mut self.objects.buffers,
            root_slab: &mut self.objects.root_slab,
            table_slab: &self.objects.table_slab,
            range_slab: &self.objects.range_slab,
            res_slab: &mut self.objects.res_slab,
            copies: FxHashMap::default(),
            bytes_left: MAX_COPIED_BYTES,
            allocation_left: MAX_ALLOCATED_BYTES,
            compared: 0,
            differences: 0,
        };
        for pass in &mut self.passes {
            match pass {
                OwnedPass::Compute(commands) => {
                    for command in commands {
                        copies.patch_arguments(&mut command.arguments, None)?;
                    }
                }
                OwnedPass::Render(render) => {
                    for draw in &mut render.draws {
                        copies.patch_arguments(&mut draw.arguments, draw.fragment_root.as_mut())?;
                    }
                }
                _ => {}
            }
        }
        Ok((copies.compared, copies.differences))
    }
}

impl Copies<'_> {
    fn patch_arguments(
        &mut self,
        args: &mut Arguments,
        fragment: Option<&mut RootSpan>,
    ) -> Result<(), Fallback> {
        let mut replacements = Vec::new();
        self.patch_stage(
            &mut args.root,
            args.resources,
            &args.access,
            false,
            &mut replacements,
        )?;
        if let Some(fragment) = fragment {
            self.patch_stage(
                fragment,
                args.resources,
                &args.access,
                true,
                &mut replacements,
            )?;
        }
        let res_slice = slab_slice_mut(self.res_slab, args.resources);
        for (resource, copy) in replacements {
            res_slice[resource] = copy;
        }
        Ok(())
    }

    fn patch_stage(
        &mut self,
        root: &mut RootSpan,
        resources: super::SlabSpan,
        access: &Access,
        fragment: bool,
        replacements: &mut Vec<(usize, usize)>,
    ) -> Result<(), Fallback> {
        let tables_span = root.1;
        if tables_span.1 == 0 {
            return Ok(());
        }
        root.1 = (0, 0);
        let bad = Fallback::MutableRootArgs;
        let tables: Vec<RootTable> = slab_slice(self.table_slab, tables_span).to_vec();
        for table in tables {
            let source = *slab_slice(self.res_slab, resources)
                .get(table.resource)
                .ok_or(bad)?;
            let buffer = &self.buffers[source];
            let end = table.argument.checked_add(8).ok_or(bad)?;
            let root_bytes = slab_slice_mut(self.root_slab, root.0);
            let argument = root_bytes.get_mut(table.argument..end).ok_or(bad)?;
            if !buffer.root_table
                || buffer.buf.contents().as_ptr().cast::<u8>().cast_const() != buffer.base
                || argument != self.metal.gpu_address(buffer, buffer.base).to_le_bytes()
            {
                return Err(bad);
            }
            if let RootTableLayout::Strides {
                entries,
                stride_bits,
                ..
            } = table.layout
            {
                Self::validate_strides(buffer, access, self.range_slab, fragment, entries, stride_bits)?;
            }
            let copy = self.copy_for(source, table.layout)?;
            let buffer = &self.buffers[copy];
            let address = self.metal.gpu_address(buffer, buffer.base);
            let root_bytes = slab_slice_mut(self.root_slab, root.0);
            let argument = root_bytes.get_mut(table.argument..end).ok_or(bad)?;
            argument.copy_from_slice(&address.to_le_bytes());
            self.compared += 1;
            self.differences += u64::from(argument != address.to_le_bytes());
            replacements.push((table.resource, copy));
        }
        Ok(())
    }

    fn validate_strides(
        buffer: &Buffer,
        access: &Access,
        range_slab: &[HeapRange],
        fragment: bool,
        entries: usize,
        stride_bits: u32,
    ) -> Result<(), Fallback> {
        let stage = if fragment {
            STAGE_FRAGMENT
        } else {
            STAGE_FIRST
        };
        let bad = Fallback::MutableRootArgs;
        if access.all_stages & stage != 0 || entries > buffer.buf.length() / 4 {
            return Err(bad);
        }
        let mut bounded = false;
        for range in slab_slice(range_slab, access.ranges)
            .iter()
            .filter(|range| range.fragment == fragment)
        {
            if range.end > entries || range.start >= range.end {
                return Err(bad);
            }
            bounded = true;
            for index in range.start..range.end {
                // SAFETY: this is a host-written table. Its storage is held and the title
                // thread is the only writer. The range is inside the first plane.
                let word = unsafe { buffer.base.cast::<u32>().add(index).read() };
                // A zero stride can select a reserved null slot outside the sealed heap.
                if word & stride_bits == 0 {
                    return Err(bad);
                }
            }
        }
        bounded.then_some(()).ok_or(bad)
    }

    fn copy_for(&mut self, source: usize, layout: RootTableLayout) -> Result<usize, Fallback> {
        if let Some(&copy) = self.copies.get(&(source, layout)) {
            return Ok(copy);
        }
        let bad = Fallback::MutableRootArgs;
        let source_buffer = &self.buffers[source];
        let source_len = source_buffer.buf.length();
        let (len, first, second): (usize, Range<usize>, Option<Range<usize>>) = match layout {
            RootTableLayout::Addresses { entries } => {
                if entries.max(1).checked_mul(32).ok_or(bad)? > source_len {
                    return Err(bad);
                }
                // Keep the ordered table's padding as well as its live entries.
                (source_len, 0..source_len, None)
            }
            RootTableLayout::Strides {
                entries,
                plane_words,
                ..
            } => {
                if entries > plane_words {
                    return Err(bad);
                }
                let plane = plane_words.checked_mul(4).ok_or(bad)?;
                let len = plane.checked_mul(2).ok_or(bad)?;
                let live = entries * 4;
                // Only live heap entries are ever written in either plane. Keep the full
                // shader layout and let the fresh zeroed pages supply the remaining entries.
                (len, 0..live, Some(plane..plane + live))
            }
        };
        if len > source_len {
            return Err(bad);
        }
        let copied = first.len() + second.as_ref().map_or(0, Range::len);
        self.bytes_left = self.bytes_left.checked_sub(copied).ok_or(bad)?;
        self.allocation_left = self.allocation_left.checked_sub(len).ok_or(bad)?;
        let (buffer, dest) = self.metal.host_buffer(len).map_err(|_| bad)?;
        for range in std::iter::once(first).chain(second) {
            // SAFETY: the source and fresh destination are disjoint, mapped for the whole
            // validated range, and the title thread is the only table writer.
            unsafe {
                let original =
                    std::slice::from_raw_parts(source_buffer.base.add(range.start), range.len());
                let target = std::slice::from_raw_parts_mut(dest.add(range.start), range.len());
                target.copy_from_slice(original);
                self.compared += 1;
                self.differences += u64::from(target != original);
            }
        }
        let copy = self.buffers.len();
        self.buffers.push(buffer);
        self.copies.insert((source, layout), copy);
        Ok(copy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{HeapRange, RootArgs};

    #[test]
    fn root_snapshot_keeps_constants_and_stride_planes_and_rejects_a_null_stride() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (buffer, address) = metal.host_root_table(64).unwrap();
        let gpu = metal.gpu_address(&buffer, address);
        // SAFETY: this fresh shared buffer holds both planes and no GPU work reads it.
        unsafe {
            address.cast::<u32>().write(4);
            address.cast::<u32>().add(8).write(17);
        }
        let layout = RootTableLayout::Strides {
            entries: 2,
            plane_words: 8,
            stride_bits: 0xff,
        };
        let mut root = RootArgs::default()
            .constants(&[0x1234_5678])
            .table(gpu, 0, layout);
        let tables = root.take_tables();
        let mut root_slab = root.0.clone();
        let range_slab = vec![
            HeapRange { start: 0, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let mut res_slab = vec![0usize];
        let mut buffers = vec![buffer];
        let mut copies = Copies {
            metal: &metal,
            buffers: &mut buffers,
            root_slab: &mut root_slab,
            table_slab: &tables,
            range_slab: &range_slab,
            res_slab: &mut res_slab,
            copies: FxHashMap::default(),
            bytes_left: 64,
            allocation_left: 64,
            compared: 0,
            differences: 0,
        };
        let access = |idx: u32| Access {
            all_stages: 0,
            all_writes: false,
            ranges_complete: false,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: true,
            has_root_buffers: true,
            ranges: (idx, 1),
        };
        let root_span: RootSpan = ((0, root.0.len() as u32), (0, tables.len() as u32));
        let mut args = Arguments {
            root: root_span,
            resources: (0, 1),
            access: access(0),
            indirect: None,
            count: None,
        };
        assert_eq!(
            copies.patch_arguments(&mut args, None),
            Err(Fallback::MutableRootArgs)
        );
        assert!(copies.copies.is_empty());

        args.root = root_span;
        args.access = access(1);
        copies.patch_arguments(&mut args, None).unwrap();
        assert_eq!((copies.compared, copies.differences), (3, 0));
        let frozen = &copies.buffers[copies.res_slab[0]];
        let frozen_address = metal.gpu_address(frozen, frozen.base);
        assert_ne!(gpu, frozen_address);
        assert_eq!(&copies.root_slab[..8], &root.0[..8]);
        assert_eq!(&copies.root_slab[8..], &frozen_address.to_le_bytes());
        assert_eq!(args.root.1.1, 0);
        // SAFETY: both buffers are mapped. No GPU work references either buffer.
        unsafe {
            address.cast::<u32>().write(0);
            address.cast::<u32>().add(8).write(0);
            assert_eq!(frozen.base.cast::<u32>().read(), 4);
            assert_eq!(frozen.base.cast::<u32>().add(8).read(), 17);
        }
    }
}
