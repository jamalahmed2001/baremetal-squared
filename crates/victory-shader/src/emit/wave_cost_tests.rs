//! Offline probe of wave32-host exchange cost, and halves-local readlane tests.

use super::lower::{self, Lowered, Parts};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{Container, FourCC, io, resource};

fn lower_native(native: &NativeProgram) -> Result<Lowered, crate::ShaderError> {
    let (p, st) = crate::range::build_with_thread_counts(
        &native.patched_code(),
        native.wave64,
        native.vgprs,
        false,
    )?;
    let st = st?;
    let res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), true)?;
    let io = io::raise_graphics(&p, native, false)?;
    lower::lower_graphics_pruned(
        &Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            mesh_fit: Default::default(),
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: true,
            paired_waves: false,
            zero_copy_memory: true,
            rect_list: false,
            copy_params: [0; 32],
            bvh_no_hit: false,
            view_marks: false,
        },
        false,
        None,
        super::Options {
            wave32_host: true,
            zero_copy_memory: true,
            ..Default::default()
        },
    )
}

fn cs64(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn corpus_wave32_exchange_counts() {
    let Some(dir) = std::env::var_os("VICTORY_WAVE_COST_CORPUS") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("corpus folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    eprintln!("file\tthreads\twave64\tconsole_flow\tbarriers\txchg\twave_size");
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy();
        let bytes = std::fs::read(&path).expect("read");
        match (|| {
            let c = Container::parse(&bytes)?;
            let dxil = c
                .part(FourCC::DXIL)
                .or(c.part(FourCC::ACCC))
                .ok_or(crate::ShaderError::Malformed("no DXIL part"))?;
            let native = crate::native_programs(dxil.data)?
                .into_iter()
                .find(|p| matches!(p.stage, HwStage::Cs | HwStage::Ms | HwStage::Vs | HwStage::Ps))
                .ok_or(crate::ShaderError::Malformed("no program"))?;
            let threads = match &native.io {
                StageIo::Cs(cs) => format!("{}x{}x{}", cs.threads[0], cs.threads[1], cs.threads[2]),
                _ => "-".into(),
            };
            let l = lower_native(&native)?;
            Ok::<_, crate::ShaderError>((native.wave64, threads, l))
        })() {
            Ok((wave64, threads, l)) => eprintln!(
                "{name}\t{threads}\t{wave64}\t{}\t{}\t{}\t{:?}",
                l.console_flow, l.barriers, l.exchanges, l.wave_size
            ),
            Err(e) => eprintln!("{name}\tREFUSED\t{e}\t\t\t\t"),
        }
    }
}

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn constant_readlane_over_full_exec_still_exchanges() {
    // Full EXEC reaches both halves: a named-lane read of lane 5 (or 40)
    // still needs the cross-half xchg (2 barriers).
    let low = [
        0x3402_0082u32,
        0xD760_0004,
        0x0001_0B01,
        0x7E0A_0204,
        S_ENDPGM,
    ];
    let high = [
        0x3402_0082,
        0xD760_0004,
        0x0001_5101,
        0x7E0A_0204,
        S_ENDPGM,
    ];
    let low = lower_native(&cs64(&low)).expect("lowers");
    assert_eq!(low.wave_size, Some(32));
    assert_eq!((low.barriers, low.exchanges), (2, true));
    let high = lower_native(&cs64(&high)).expect("lowers");
    assert_eq!(high.wave_size, Some(32));
    assert_eq!((high.barriers, high.exchanges), (2, true));
}

#[test]
fn constant_exec_half_makes_same_half_readlane_local() {
    let words = [
        0xBEFE_03C1u32,
        0xBEFF_0380,
        0x3402_0082,
        0xD760_0004,
        0x0001_0B01,
        0x7E0A_0204,
        S_ENDPGM,
    ];
    let l = lower_native(&cs64(&words)).expect("lowers");
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(
        (l.barriers, l.exchanges),
        (0, false),
        "lower-half EXEC + lane 5: halves-local only"
    );
    assert!(!l.wave_read_lane_calls.is_empty());
}
