//! Disassembles a dumped code piece: `VICTORY_PIECE=<file> [VICTORY_WAVE32=1] cargo run --example disasm`;
//! `VICTORY_CONTAINER=<file>` takes the code of a guessed graphics container (`FSPG` part) instead.
//!
//! `VICTORY_AT=<hex>` prints only the instructions within `VICTORY_WINDOW` (default 12) either
//! side of that code offset: how a refusal's offset is turned into the instruction that caused it.
//! `VICTORY_CONTAINER` goes through `native_programs`, which is how the translator reads an
//! `ACCC` part; the part's data is not the code, so slicing it does not work.

fn main() {
    let code = if let Ok(path) = std::env::var("VICTORY_CONTAINER") {
        let bytes = std::fs::read(path).expect("readable container");
        let c = victory_shader::Container::parse(&bytes).expect("a container");
        let part = c
            .part(victory_shader::FourCC::DXIL)
            .or_else(|| c.part(victory_shader::FourCC::ACCC))
            .expect("a DXIL or ACCC part");
        victory_shader::native_programs(part.data)
            .expect("parsable native programs")
            .into_iter()
            .next()
            .expect("a program")
            .code
    } else {
        let path = std::env::var("VICTORY_PIECE").expect("VICTORY_PIECE names a dumped code piece");
        std::fs::read(path).expect("readable piece")
    };
    let wave64 = std::env::var_os("VICTORY_WAVE32").is_none();
    let at = std::env::var("VICTORY_AT")
        .ok()
        .and_then(|v| usize::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let window: usize = std::env::var("VICTORY_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    match victory_shader::gfx10::decode(&code) {
        Ok(list) => {
            for i in list {
                if let Some(at) = at
                    && (i.offset + 16 < at.saturating_sub(window * 16)
                        || i.offset > at + window * 16)
                {
                    continue;
                }
                let here = if at.is_some_and(|at| (i.offset..i.offset + 16).contains(&at)) {
                    " <== refusal"
                } else {
                    ""
                };
                println!("{:04x}: {}{}", i.offset, i.text(wave64), here);
            }
        }
        Err(e) => println!("decode failed: {e}"),
    }
}
