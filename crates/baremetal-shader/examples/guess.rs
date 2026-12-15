//! Translates a dumped graphics piece pair as the guessed path does:
//! `BAREMETAL_CODE=<code> BAREMETAL_META=<metadata> BAREMETAL_STAGE=vs|ps cargo run --example guess`.

fn main() {
    let read = |k: &str| std::fs::read(std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"))).expect("readable piece");
    let stage = match std::env::var("BAREMETAL_STAGE").as_deref() {
        Ok("ps") => baremetal_shader::HwStage::Ps,
        _ => baremetal_shader::HwStage::Vs,
    };
    let c = if std::env::var_os("BAREMETAL_CONTAINER").is_some() {
        read("BAREMETAL_CONTAINER")
    } else {
        baremetal_shader::emit::graphics::container(stage, &read("BAREMETAL_CODE"), &read("BAREMETAL_META")).expect("container")
    };
    let options = baremetal_shader::emit::Options { wave32_host: true, zero_copy_memory: true, rect_list: std::env::var_os("BAREMETAL_RECT").is_some(), ..Default::default() };
    match baremetal_shader::emit::translate_with(&c, options) {
        Ok(h) => {
            println!("{:?} dxil {} bytes", h.stage, h.dxil.len());
            println!("user_data {:?}", h.user_data);
            println!("table_entries {:?}", h.table_entries);
            println!("cbvs {:?} srvs {:?} uavs {:?} memory {} heap {} view_addresses {}", h.root_cbvs, h.root_srvs, h.root_uavs, h.memory, h.heap, h.view_addresses);
            if let Ok(p) = std::env::var("BAREMETAL_DXIL") {
                std::fs::write(p, &h.dxil).expect("writable");
            }
        }
        Err(e) => println!("translation failed: {e}"),
    }
}
