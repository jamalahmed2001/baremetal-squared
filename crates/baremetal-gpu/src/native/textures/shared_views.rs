//! Placed views can outlive their resource object and become aliases of its successor.

use baremetal_core::fast_hash::FxHashMap;

use super::TextureInfo;

type View = (u64, usize, TextureInfo);

pub(crate) struct SharedViews {
    by_owner: FxHashMap<usize, Vec<View>>,
    by_view: Option<FxHashMap<usize, usize>>,
}

impl Default for SharedViews {
    fn default() -> Self {
        // Keep the reverse index this branch already maintained via `shared_by_view`.
        // `BAREMETAL_TEXTURE_ALIAS_OWNER_INDEX=0` falls back to the linear scan.
        Self::new(
            baremetal_core::switches::TEXTURE_ALIAS_OWNER_INDEX.on()
                || std::env::var_os("BAREMETAL_TEXTURE_ALIAS_OWNER_INDEX").is_none(),
        )
    }
}

impl SharedViews {
    fn new(indexed: bool) -> Self {
        Self {
            by_owner: FxHashMap::default(),
            by_view: indexed.then(FxHashMap::default),
        }
    }

    pub(crate) fn get(&self, owner: &usize) -> Option<&[View]> {
        self.by_owner.get(owner).map(Vec::as_slice)
    }

    pub(super) fn len(&self) -> usize {
        self.by_owner.len()
    }

    pub(crate) fn owner(&self, view: usize) -> Option<usize> {
        if let Some(index) = &self.by_view {
            return index.get(&view).copied();
        }
        self.by_owner
            .iter()
            .find(|(_, views)| views.iter().any(|(_, key, _)| *key == view))
            .map(|(&owner, _)| owner)
    }

    pub(super) fn info(&self, view: usize) -> Option<&TextureInfo> {
        if self.by_view.is_none() {
            return self
                .by_owner
                .values()
                .flatten()
                .find(|(_, key, _)| *key == view)
                .map(|(_, _, info)| info);
        }
        self.get(&self.owner(view)?)?
            .iter()
            .find(|(_, key, _)| *key == view)
            .map(|(_, _, info)| info)
    }

    /// Inserts views which are detached or have been taken from a retiring owner.
    pub(super) fn extend(&mut self, owner: usize, views: impl IntoIterator<Item = View>) {
        for view in views {
            if let Some(index) = &mut self.by_view {
                let previous = index.insert(view.1, owner);
                debug_assert!(previous.is_none(), "view must be detached first");
            }
            self.by_owner.entry(owner).or_default().push(view);
        }
    }

    pub(super) fn take(&mut self, owner: usize) -> Vec<View> {
        let views = self.by_owner.remove(&owner).unwrap_or_default();
        if let Some(index) = &mut self.by_view {
            for (_, key, _) in &views {
                index.remove(key);
            }
        }
        views
    }

    pub(super) fn detach(&mut self, view: usize) {
        let Some(index) = &mut self.by_view else {
            self.by_owner.retain(|_, views| {
                views.retain(|(_, key, _)| *key != view);
                !views.is_empty()
            });
            return;
        };
        if let Some(owner) = index.remove(&view) {
            let views = self.by_owner.get_mut(&owner).expect("indexed owner");
            views.retain(|(_, key, _)| *key != view);
            if views.is_empty() {
                self.by_owner.remove(&owner);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};

    #[test]
    fn indexed_and_reference_paths_agree_after_alias_moves() {
        let memory = [0u8; 4];
        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 1,
            height: 1,
            depth_or_layers: 1,
            flags: 0,
            layout: Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: 1,
                height: 1,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .unwrap(),
            memory: memory.as_ptr(),
            size: memory.len(),
        };
        for indexed in [false, true] {
            let mut views = SharedViews::new(indexed);
            views.extend(1, [(100, 10, info.clone()), (200, 20, info.clone())]);
            assert_eq!(views.owner(10), Some(1));
            assert_eq!(views.info(20).unwrap().memory, memory.as_ptr());

            views.detach(10);
            views.extend(2, [(100, 10, info.clone())]);
            assert_eq!(views.get(&1).unwrap()[0].1, 20);
            assert_eq!(views.owner(10), Some(2));

            let mut heirs = views.take(1);
            assert_eq!(views.owner(20), None);
            heirs.push((300, 30, info.clone()));
            views.extend(2, heirs);
            assert_eq!(views.owner(20), Some(2));
            assert_eq!(views.owner(30), Some(2));
            views.detach(10);
            assert_eq!(
                views.take(2).iter().map(|v| v.1).collect::<Vec<_>>(),
                [20, 30]
            );
            assert_eq!(views.len(), 0);
            assert!(views.info(20).is_none());
            assert!(views.owner(30).is_none());
        }
    }
}
