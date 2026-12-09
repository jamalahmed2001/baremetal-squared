//! Immutable argument bytes for recorded translated shader stages.
//! Recording reads list state only. Execution still resolves every live binding.

use std::sync::{Arc, OnceLock};

use baremetal_backend::{backend::RootArgs, resources::GraphicsBackend};
use baremetal_shader::{
    RootType,
    emit::{DISPATCH_THREADS, FRAME_SECONDS, QUAD_SAMPLE_MASK, UserData},
};

use super::list::{Binding, Root};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Replay,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        use baremetal_core::switches::RECORD_ROOT_ARGS;
        match RECORD_ROOT_ARGS.var().as_deref() {
            Ok("1") => Mode::Replay,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

pub(super) enum Input<'a> {
    Constants(&'a [u32]),
    Table(u32),
    View,
}

impl<'a> Input<'a> {
    pub(super) fn from_root<B: GraphicsBackend>(root: &'a Root<B>) -> Self {
        match root {
            Root::Constants(words) => Self::Constants(words),
            Root::Table(heap, at) => Self::Table(table_offset(*at, heap.kind)),
            Root::View(_) => Self::View,
        }
    }
}

fn table_offset(at: usize, kind: baremetal_backend::resources::HeapKind) -> u32 {
    (at as u64 * table_step(kind)) as u32
}

pub(super) fn table_step(kind: baremetal_backend::resources::HeapKind) -> u64 {
    use baremetal_backend::resources::HeapKind;
    u64::from(crate::descriptor::increment(u32::from(kind == HeapKind::Sampler)).unwrap_or(32))
}

type StageLayout<'a> = (usize, &'a [UserData]);

fn shader_stages(binding: &Binding) -> [Option<StageLayout<'_>>; 2] {
    fn stage(binding: &Binding) -> StageLayout<'_> {
        (binding.dwords, &binding.user_data)
    }
    [Some(stage(binding)), binding.ps.as_deref().map(stage)]
}

/// The pipeline metadata a list-local recorder can read under its list lock.
#[cfg(target_os = "macos")]
pub(super) struct Layout([Option<(usize, Box<[UserData]>)>; 2]);

#[cfg(target_os = "macos")]
impl Layout {
    pub(super) fn publish(binding: &Binding) -> Option<Self> {
        (mode() != Mode::Off).then(|| {
            Self(
                shader_stages(binding)
                    .map(|stage| stage.map(|(dwords, words)| (dwords, words.into()))),
            )
        })
    }

    pub(super) fn capture<'a>(
        &self,
        input: impl Fn(u8) -> Option<Input<'a>>,
        threads: [u32; 3],
        quad_mask: Option<u8>,
    ) -> Option<Arc<RecordedArgs>> {
        let stages = self.0.each_ref().map(|stage| {
            stage
                .as_ref()
                .map(|(dwords, words)| (*dwords, words.as_ref()))
        });
        RecordedArgs::from_stages(stages, input, threads, quad_mask)
    }
}

pub struct RecordedArgs {
    pub(super) first: Option<Stage>,
    pub(super) fragment: Option<Stage>,
}

impl RecordedArgs {
    fn from_stages<'a>(
        [first, fragment]: [Option<StageLayout<'_>>; 2],
        input: impl Fn(u8) -> Option<Input<'a>>,
        threads: [u32; 3],
        quad_mask: Option<u8>,
    ) -> Option<Arc<Self>> {
        let first =
            first.and_then(|(dwords, words)| Stage::capture(dwords, words, &input, threads, None));
        let fragment = fragment
            .and_then(|(dwords, words)| Stage::capture(dwords, words, &input, threads, quad_mask));
        (first.is_some() || fragment.is_some()).then(|| Arc::new(Self { first, fragment }))
    }

    pub(super) fn capture<B: GraphicsBackend>(
        binding: Option<&Binding>,
        root: &[Option<Root<B>>],
        threads: [u32; 3],
        quad_mask: Option<u8>,
    ) -> Option<Arc<Self>> {
        let binding = binding.filter(|_| mode() != Mode::Off)?;
        let input = |slot: u8| root.get(usize::from(slot))?.as_ref().map(Input::from_root);
        Self::from_stages(shader_stages(binding), input, threads, quad_mask)
    }
}

pub(super) struct Stage {
    bytes: RootArgs,
    live: Vec<UserData>,
}

impl Stage {
    pub(super) fn capture<'a>(
        dwords: usize,
        words: &[UserData],
        input: &impl Fn(u8) -> Option<Input<'a>>,
        threads: [u32; 3],
        quad_mask: Option<u8>,
    ) -> Option<Self> {
        if dwords == 0 || words.is_empty() {
            return None;
        }
        let mut bytes = RootArgs::default();
        let base = bytes.zeroed_dwords(dwords);
        let mut live: Vec<UserData> = Vec::new();
        for &word in words {
            let index = word.index as usize;
            if index >= dwords {
                return None;
            }
            let value = match word.slot {
                DISPATCH_THREADS => threads
                    .get(word.dword as usize)
                    .copied()
                    .unwrap_or(u32::MAX),
                QUAD_SAMPLE_MASK => u32::from(quad_mask.unwrap_or(0xf)),
                FRAME_SECONDS => {
                    live.push(word);
                    continue;
                }
                slot => match (word.root, input(slot)?) {
                    (RootType::Constants, Input::Constants(c)) => {
                        c.get(word.dword as usize).copied().unwrap_or(0)
                    }
                    (RootType::Table, Input::Table(offset)) => offset,
                    (RootType::Descriptor, Input::View) => {
                        live.push(word);
                        continue;
                    }
                    _ => return None,
                },
            };
            // Applying live words after fixed words would change their overwrite order.
            if live.iter().any(|fixup| fixup.index == word.index) {
                return None;
            }
            bytes.set_dword(base, index, value);
        }
        (live.len() < words.len()).then_some(Self { bytes, live })
    }

    /// Fill the fixups from the legacy evaluation, which has already performed its side effects.
    fn check(&self, words: &[UserData], legacy: &[u8]) {
        let expected_live = words.iter().filter(|u| match u.slot {
            FRAME_SECONDS => true,
            DISPATCH_THREADS | QUAD_SAMPLE_MASK => false,
            _ => u.root == RootType::Descriptor,
        });
        let layout_mismatch = legacy.len() != self.bytes.0.len() || !expected_live.eq(&self.live);
        let mut candidate = self.bytes.0.clone();
        if !layout_mismatch {
            for word in &self.live {
                let start = word.index as usize * 4;
                candidate[start..start + 4].copy_from_slice(&legacy[start..start + 4]);
            }
        }
        parity::note(legacy, &candidate, layout_mismatch);
    }
}

pub(super) enum Replay<'a> {
    Legacy,
    Recorded(&'a Stage),
    Check(&'a Stage),
}

impl<'a> Replay<'a> {
    pub(super) fn for_stage(stage: Option<&'a Stage>) -> Self {
        match stage {
            Some(stage) => match mode() {
                Mode::Replay => Self::Recorded(stage),
                Mode::Check => Self::Check(stage),
                Mode::Off => Self::Legacy,
            },
            None => Self::Legacy,
        }
    }

    pub(super) fn start(
        &self,
        args: &mut RootArgs,
        dwords: usize,
        words: &'a [UserData],
    ) -> &'a [UserData] {
        match self {
            Self::Recorded(stage) => {
                args.0.extend_from_slice(&stage.bytes.0);
                &stage.live
            }
            Self::Legacy | Self::Check(_) => {
                args.zeroed_dwords(dwords);
                words
            }
        }
    }

    pub(super) fn compare(&self, words: &[UserData], legacy: &[u8]) {
        if let Self::Check(stage) = self {
            stage.check(words, legacy);
        }
    }
}

mod parity {
    use std::sync::{
        Once,
        atomic::{AtomicU64, Ordering::Relaxed},
    };

    pub(super) fn note(legacy: &[u8], candidate: &[u8], layout_mismatch: bool) {
        static FIRST_DIFF: Once = Once::new();
        static STAGES: AtomicU64 = AtomicU64::new(0);
        static DIFFS: AtomicU64 = AtomicU64::new(0);
        static LAYOUT_DIFFS: AtomicU64 = AtomicU64::new(0);

        let diffs = legacy.iter().zip(candidate).filter(|(a, b)| a != b).count();
        if diffs != 0 || layout_mismatch {
            DIFFS.fetch_add(diffs as u64, Relaxed);
            LAYOUT_DIFFS.fetch_add(u64::from(layout_mismatch), Relaxed);
            FIRST_DIFF.call_once(|| {
                eprintln!("RECORD_ROOT_ARGS first mismatch differing_bytes={diffs} layout={layout_mismatch}");
            });
        }
        let stages = STAGES.fetch_add(1, Relaxed) + 1;
        if stages == 1 || stages.is_multiple_of(65_536) {
            eprintln!(
                "RECORD_ROOT_ARGS stages={stages} diffs={} layout_diffs={}",
                DIFFS.load(Relaxed),
                LAYOUT_DIFFS.load(Relaxed)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_table_offsets_and_keeps_live_fixups_in_order() {
        use baremetal_backend::resources::HeapKind;
        let word = |index, slot, root, dword| UserData {
            index,
            slot,
            root,
            dword,
        };
        let words = [
            word(0, 0, RootType::Table, 0),
            word(1, FRAME_SECONDS, RootType::Constants, 0),
            word(2, 1, RootType::Table, 0),
            word(3, 2, RootType::Descriptor, 0),
            word(4, 3, RootType::Constants, 1),
        ];
        let stage = Stage::capture(
            6,
            &words,
            &|slot| match slot {
                0 => Some(Input::Table(table_offset(5, HeapKind::Resource))),
                1 => Some(Input::Table(table_offset(3, HeapKind::Sampler))),
                2 => Some(Input::View),
                3 => Some(Input::Constants(&[42])),
                _ => None,
            },
            [u32::MAX; 3],
            None,
        )
        .unwrap();
        let mut args = RootArgs::default().constants(&[31]);
        let start = args.0.len();
        let live = Replay::Recorded(&stage).start(&mut args, 6, &words);
        assert_eq!(live, &[words[1], words[3]]);
        args.set_dword(start, 1, 16);
        args.set_dword(start, 3, 48);
        assert_eq!(
            args.0,
            RootArgs::default()
                .constants(&[31, 160, 16, 48, 48, 0, 0])
                .0
        );
    }

    #[test]
    fn falls_back_for_unset_and_incompatible_roots_or_reordered_overwrites() {
        let fixed = UserData {
            index: 0,
            slot: 0,
            root: RootType::Constants,
            dword: 0,
        };
        let live = UserData {
            slot: FRAME_SECONDS,
            ..fixed
        };
        assert!(Stage::capture(4, &[fixed], &|_| None, [0; 3], None).is_none());
        assert!(Stage::capture(4, &[fixed], &|_| Some(Input::View), [0; 3], None).is_none());
        let input = |_| Some(Input::Constants(&[42]));
        assert!(Stage::capture(4, &[live, fixed], &input, [0; 3], None).is_none());
        assert!(Stage::capture(4, &[fixed, live], &input, [0; 3], None).is_some());
    }
}
