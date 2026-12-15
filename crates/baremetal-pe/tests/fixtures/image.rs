/// A minimal PE32+ image: one section at RVA 0x1000 holding `body`, with
/// the export directory (RVA 0x1000, 0x80 bytes) pointing at it.
fn synthetic_image(body: &[u8]) -> Vec<u8> {
    let mut d = vec![0u8; 0x200];
    d[0..2].copy_from_slice(b"MZ");
    d[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    d[0x40..0x44].copy_from_slice(b"PE\0\0");
    d[0x44..0x46].copy_from_slice(&MACHINE_AMD64.to_le_bytes());
    d[0x46..0x48].copy_from_slice(&1u16.to_le_bytes()); // sections
    d[0x54..0x56].copy_from_slice(&240u16.to_le_bytes()); // optional header size
    d[0x56..0x58].copy_from_slice(&0x2022u16.to_le_bytes()); // DLL, large address aware
    let opt = 0x58;
    d[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
    d[opt + 24..opt + 32].copy_from_slice(&0x1_8000_0000u64.to_le_bytes());
    d[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    d[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    d[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes());
    d[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    d[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    d[opt + 112..opt + 116].copy_from_slice(&0x1000u32.to_le_bytes());
    d[opt + 116..opt + 120].copy_from_slice(&0x80u32.to_le_bytes());
    let sec = opt + 240;
    d[sec..sec + 6].copy_from_slice(b".edata");
    d[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes()); // virtual size
    d[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    d[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // raw size
    d[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // raw offset
    d.extend_from_slice(body);
    d.resize(0x400, 0);
    d
}

/// A PE executable with one import by ordinal, an IAT, and a file-backed entry point.
/// Built in memory so tests exercise the same layout on every host.
fn test_executable() -> Vec<u8> {
    let mut data = synthetic_image(&[]);
    let opt = layout::optional_header_offset(&data).unwrap();
    let flags = layout::file_header_offset(&data).unwrap() + layout::FILE_HEADER_CHARACTERISTICS;
    data[flags..flags + 2].copy_from_slice(&0x22u16.to_le_bytes());
    let entry = opt + layout::OPT_ADDRESS_OF_ENTRY_POINT;
    data[entry..entry + 4].copy_from_slice(&0x1100u32.to_le_bytes());
    data[opt + layout::OPT_DATA_DIRECTORY..opt + layout::OPT_DATA_DIRECTORY + 8].fill(0);
    let import = layout::data_directory_offset(&data, layout::dir::IMPORT).unwrap();
    data[import..import + 4].copy_from_slice(&0x1000u32.to_le_bytes());
    data[import + 4..import + 8].copy_from_slice(&40u32.to_le_bytes());
    let iat = layout::data_directory_offset(&data, layout::dir::IAT).unwrap();
    data[iat..iat + 4].copy_from_slice(&0x1060u32.to_le_bytes());
    data[iat + 4..iat + 8].copy_from_slice(&16u32.to_le_bytes());
    // Import descriptor at section start, followed by a null descriptor.
    data[0x200..0x204].copy_from_slice(&0x1040u32.to_le_bytes());
    data[0x20c..0x210].copy_from_slice(&0x1080u32.to_le_bytes());
    data[0x210..0x214].copy_from_slice(&0x1060u32.to_le_bytes());
    let ordinal = (1u64 << 63) | 7;
    data[0x240..0x248].copy_from_slice(&ordinal.to_le_bytes());
    data[0x260..0x268].copy_from_slice(&ordinal.to_le_bytes());
    data[0x280..0x286].copy_from_slice(b"t.dll\0");
    data
}
