//! Reads of many heap entries' views under few locks of the view table (#13), in place of
//! [`crate::descriptor::view`]'s one lock and one copy of the view per entry.
use super::*;
use crate::descriptor::{View, ViewRecords};

/// Entries read under one lock of the view table: a scan of a whole heap takes it again every
/// `CHUNK` entries, so the title's view creation on other threads is not held up for long.
const CHUNK: usize = 1024;

/// What an entry shows for sampling, decoded under the view table's lock: a resource object's
/// key, or a placed texture's address and description. [`NativeHost::shown_texture`] resolves it
/// once that lock is dropped.
#[cfg(target_os = "macos")]
pub(crate) type Shown = std::result::Result<(u64, [u32; 14]), usize>;

impl<B: DescriptorBackend> NativeHost<B> {
    /// `f(index, view)` for each entry of `heap` that names a current view, as
    /// [`crate::descriptor::view`] finds it, [`CHUNK`] entries per lock of the view table. Each
    /// record is read with [`Self::entry_record`] (bounded, readable heaps only, #19): `f` must not
    /// record, forget or look up views.
    pub(super) fn each_view(&self, heap: &NativeHeap<B>, mut f: impl FnMut(usize, &View)) {
        for first in (0..heap.count).step_by(CHUNK) {
            let views = crate::descriptor::view_records();
            for index in first..heap.count.min(first + CHUNK) {
                let record = self.entry_record(heap, index);
                #[cfg(target_os = "macos")]
                if crate::descriptor::is_direct_guest_record(&record) {
                    if let Some(view) = self.read_direct_guest_slot(heap, index)
                        .as_ref().and_then(crate::descriptor::direct_guest_view)
                    {
                        f(index, &view);
                    }
                    continue;
                }
                if let Ok(view) = views.get(record) {
                    f(index, view);
                }
            }
        }
    }

    /// The views of entries `at..at + count` of `heap`, copied out under one lock of the view
    /// table and read with [`Self::entry_record`]: for a loop whose body takes other locks or does
    /// I/O.
    pub(super) fn entries_copied(&self, heap: &NativeHeap<B>, at: usize, count: usize) -> Vec<Option<View>> {
        if count == 0 {
            return Vec::new();
        }
        let views = crate::descriptor::view_records();
        (at..at + count).map(|index| views.get(self.entry_record(heap, index)).ok().cloned()).collect()
    }

    /// What each already-read record shows for sampling ([`Self::entry_texture`] before the
    /// resource is asked), decoded [`CHUNK`] records per lock of the view table. Callers read the
    /// slots outside the lock so no memory probe runs while the view table is locked. Resolve each
    /// with [`Self::shown_texture`].
    #[cfg(target_os = "macos")]
    pub(crate) fn records_shown(records: &[[u8; 12]]) -> Vec<Option<Shown>> {
        if records.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(records.len());
        for chunk in records.chunks(CHUNK) {
            let views = crate::descriptor::view_records();
            out.extend(chunk.iter().map(|&record| shown(&views, record)));
        }
        out
    }

    /// The texture an entry shows ([`Self::records_shown`]): its key, and for a texture the title
    /// placed itself the address and description. Asks the resource with no lock of the view
    /// table held.
    #[cfg(target_os = "macos")]
    pub(crate) fn shown_texture(shown: Shown) -> Option<(usize, Option<(u64, [u32; 14])>)> {
        match shown {
            // What `texture_info_of` would answer, without building the layout each time (#345).
            Err(r) => {
                let r_obj = r as crate::object::This;
                (crate::resource::is_resource(r_obj)
                    && crate::resource::is_texture_described(r_obj))
                .then_some((r, None))
            }
            Ok((address, res)) => Some((
                super::super::textures::placed_key(address, &res),
                Some((address, res)),
            )),
        }
    }
}

/// What `record` shows for sampling, read in place under `views`: a shader-resource view's
/// object, or a placed texture's address and description. `None` for any other record (a buffer
/// placed as memory, an unordered access view, nothing).
#[cfg(target_os = "macos")]
pub(super) fn shown(views: &ViewRecords, record: [u8; 12]) -> Option<Shown> {
    match views.get(record).ok()? {
        View::Shader(r, _) => Some(Err(*r)),
        View::Placed(false, res, d) if res[0] > 1 => {
            Some(Ok((u64::from(d[10]) | u64::from(d[11]) << 32, *res)))
        }
        _ => None,
    }
}
