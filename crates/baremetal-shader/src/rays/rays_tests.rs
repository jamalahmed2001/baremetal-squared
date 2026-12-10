//! VRT1 ABI contract constants must match metalx/main bit-for-bit.

use super::abi::{
    self, IMAGE_ROOT, INSTANCE_BASE, INSTANCE_STRIDE, MARK_POINTER, ROOT_POINTER, STUB, STUB_MAGIC,
    TRIANGLE, TRIANGLE_POINTER,
};

#[test]
fn the_image_pointers_name_the_contract_bytes() {
    let image = 0x12_3456_7800u64;
    assert_eq!(ROOT_POINTER, 0x25);
    assert_eq!(node(image, ROOT_POINTER), (image + 0x100, 5));
    assert_eq!(node(image, MARK_POINTER), (image + 0x100, 4));
    assert_eq!(
        node(image, TRIANGLE_POINTER),
        (image + u64::from(TRIANGLE), 0)
    );
    assert_eq!(TRIANGLE - IMAGE_ROOT + 48, 112);
    for i in [0, 1, 2, 4095, 5999] {
        let at = image + u64::from(INSTANCE_BASE + INSTANCE_STRIDE * i);
        assert_eq!(node(image, abi::instance_pointer(i)), (at, 6));
        assert!(abi::instance_pointer(i) < 1 << 29);
    }
    assert_eq!(STUB_MAGIC.to_le_bytes(), *b"VRT1");
    assert_eq!(abi::STUB_SLOT, STUB + 4);
    assert_eq!(
        abi::triangle_dwords(5, 77, false),
        [5 << 8, 77, u32::MAX, 0x89]
    );
    assert_eq!(
        abi::triangle_dwords(5, 77, true),
        [5 << 8 | 1, 77, u32::MAX, 0x89]
    );
    assert_eq!(abi::IMAGE_CHILDREN, IMAGE_ROOT..IMAGE_ROOT + 16);
    assert_eq!(abi::TOP_SLOTS, 8);
    assert_eq!(abi::INSTANCE_FRONT_CCW, 0x2 << 24);
    assert_eq!(abi::DESCRIPTOR, [0, 0x8000_0000, 0xffff_ffff, 0x8900_03ff]);
    const {
        assert!(TRIANGLE > abi::GIVEN_ABOVE);
        assert!(
            abi::DONE < abi::WAITS
                && abi::WAITS < abi::ELECTED
                && abi::ELECTED <= abi::GIVEN_ABOVE
        );
    }
}

#[test]
fn candidate_dwords_encode_facing_as_denominator_sign() {
    let front = abi::candidate_dwords(2.0, 0.25, 0.5, true).map(f32::from_bits);
    assert_eq!(front, [2.0, 1.0, 0.25, 0.5]);
    let back = abi::candidate_dwords(2.0, 0.25, 0.5, false).map(f32::from_bits);
    assert_eq!(back, [-2.0, -1.0, -0.25, -0.5]);
}

/// GTA VI `image_bvh64_intersect_ray`: base 0, absolute node pointer.
#[test]
fn bvh64_base0_stub_comes_from_node_not_null_page() {
    let dest_va = 0x12_3456_7800u64;
    let stub = dest_va + u64::from(STUB);

    // Root/mark at IMAGE_ROOT: node = ((dest_va + IMAGE_ROOT) >> 3) | kind.
    let root_ptr = ((dest_va + u64::from(IMAGE_ROOT)) >> 3) | 5;
    let root_addr = abi::node_address(0, 0, root_ptr);
    assert_eq!(root_addr, dest_va + u64::from(IMAGE_ROOT));
    assert_eq!(root_addr & 0xff, 0);
    assert_eq!(abi::stub_addr(root_addr), Some(stub));
    assert_eq!(
        root_addr.wrapping_sub(u64::from(IMAGE_ROOT - STUB)),
        stub,
        "box stub_addr = node_addr - 0xC0"
    );

    let mark_ptr = ((dest_va + u64::from(IMAGE_ROOT)) >> 3) | 4;
    let mark_addr = abi::node_address(0, 0, mark_ptr);
    assert_eq!(mark_addr, dest_va + u64::from(IMAGE_ROOT));
    assert_eq!(abi::stub_addr(mark_addr), Some(stub));

    // Triangle at TRIANGLE: stub = node_addr - 0x100.
    let tri_ptr = (dest_va + u64::from(TRIANGLE)) >> 3;
    let tri_addr = abi::node_address(0, 0, tri_ptr);
    assert_eq!(tri_addr, dest_va + u64::from(TRIANGLE));
    assert_eq!(tri_addr & 0xff, u64::from(TRIANGLE & 0xff));
    assert_eq!(abi::stub_addr(tri_addr), Some(stub));
    assert_eq!(
        tri_addr.wrapping_sub(u64::from(TRIANGLE - STUB)),
        stub,
        "triangle stub_addr = node_addr - 0x100"
    );

    // Same via absolute_pointer + relative child (title's 64-bit fold).
    assert_eq!(
        abi::node_address(0, 0, abi::absolute_pointer(dest_va, ROOT_POINTER)),
        dest_va + u64::from(IMAGE_ROOT)
    );
    assert_eq!(
        abi::node_address(0, 0, abi::absolute_pointer(dest_va, TRIANGLE_POINTER)),
        dest_va + u64::from(TRIANGLE)
    );

    // The NULL-page bug: base+STUB with base 0 is 0x40, not the image stub.
    assert_ne!(abi::stub_addr(root_addr), Some(u64::from(STUB)));
    assert_eq!(abi::node_address(0, 0, ROOT_POINTER as u64), u64::from(IMAGE_ROOT));
}

#[test]
fn non_aligned_nodes_do_not_claim_a_stub() {
    let dest_va = 0x12_3456_7800u64;
    assert_eq!(abi::stub_addr(dest_va + 0x108), None);
    assert_eq!(abi::stub_addr(dest_va + 0x180), None);
    assert_eq!(abi::stub_addr(dest_va + 0x10), None);
    assert_eq!(abi::stub_addr(dest_va + 1), None);
    // Low byte 0x00 / 0x40 alone without a real image still form a stub VA;
    // the magic check then rejects non-VRT1 (soft path).
    assert!(abi::stub_addr(u64::from(IMAGE_ROOT)).is_some());
    assert!(abi::stub_addr(u64::from(TRIANGLE)).is_some());
}

/// Returned child pointers stay 32-bit relative (metalx instance_node / MARK / TRIANGLE).
#[test]
fn bvh64_returns_relative_child_pointers() {
    assert_eq!(MARK_POINTER, (IMAGE_ROOT >> 3) | 4);
    assert_eq!(TRIANGLE_POINTER, TRIANGLE >> 3);
    assert_eq!(abi::instance_pointer(0), (INSTANCE_BASE >> 3) | 6);
    assert_eq!(abi::instance_pointer(3), ((INSTANCE_BASE + 3 * INSTANCE_STRIDE) >> 3) | 6);
    // Relative + (image >> 3) rebuilds the absolute pointer the title feeds back.
    let image = 0xAB_0000_0000u64;
    let abs = abi::absolute_pointer(image, MARK_POINTER);
    assert_eq!(
        abi::node_address(0, 0, abs),
        image + u64::from(IMAGE_ROOT)
    );
}

fn node(image: u64, pointer: u32) -> (u64, u32) {
    let absolute = (image >> 3) + u64::from(pointer);
    ((absolute >> 3) << 6, (absolute & 7) as u32)
}
