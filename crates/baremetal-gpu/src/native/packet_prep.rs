//! Off-lock preparation helpers (texture bake source reads).
pub(super) mod bake;

use super::glue::MetalList;
use super::list::NativeList;
use super::title::Wait;
use baremetal_metal::metal::Metal;

fn segments(list: &MetalList) -> impl Iterator<Item = (&NativeList<Metal>, &[Wait])> {
    list.done
        .iter()
        .map(|(record, waits)| (record, waits.as_slice()))
        .chain([(&list.list, list.waits_slice())])
}
