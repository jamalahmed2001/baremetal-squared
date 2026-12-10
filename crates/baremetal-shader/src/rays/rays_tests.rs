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

fn node(image: u64, pointer: u32) -> (u64, u32) {
    let absolute = (image >> 3) + u64::from(pointer);
    ((absolute >> 3) << 6, (absolute & 7) as u32)
}
