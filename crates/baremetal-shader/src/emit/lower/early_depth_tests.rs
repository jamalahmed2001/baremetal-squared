use super::*;
use crate::{io, ir, resource, structure};

fn lowered(native: &NativeProgram) -> Result<Lowered, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    lower(&Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        mesh_fit: Default::default(),
        atomic_locks: false,
        builder_fenced: false,
        builder_coherent: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        view_marks: false,
    })
}

#[test]
fn early_depth_is_opt_in_and_requires_a_compatible_pixel_declaration() {
    let lower_pixel = |control, inputs, bits| {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: inputs,
                db_shader_control: control,
                patches: Vec::new(),
            },
            // exp null off, off, off, off done vm; s_endpgm.
            code: [0xf800_1890u32, 0, 0xbf81_0000]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        };
        let old = shader_opt::BITS.replace(Some(bits));
        let result = lowered(&native);
        shader_opt::BITS.set(old);
        result.expect("synthetic pixel shader lowers")
    };
    let before = 1 << 12;
    let early_depth = shader_opt::EARLY_DEPTH;
    let off = lower_pixel(before, 0, 0);
    let on = lower_pixel(before, 0, early_depth);
    assert!(!off.early_depth);
    assert!(on.early_depth);
    assert_ne!(off.dxil, on.dxil);
    assert!(!lower_pixel(0, 0, early_depth).early_depth);
    for incompatible in [1 << 0, 1 << 1, 1 << 2, 1 << 8] {
        assert!(!lower_pixel(before | incompatible, 0, early_depth).early_depth);
    }
    assert!(!lower_pixel(before, 1 << 14, early_depth).early_depth);
}
