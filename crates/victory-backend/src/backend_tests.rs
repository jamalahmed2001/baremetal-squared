//! Pins for the argument-buffer layout of [`crate::backend::RootArgs`]:
//! root constants appended little-endian, root views padded to 8 bytes and
//! appended as a 64-bit GPU address.

use crate::backend::RootArgs;

#[test]
fn root_constants_append_little_endian_words() {
    let a = RootArgs::default().constants(&[0x0102_0304, 0x0506_0708]);
    assert_eq!(
        a.as_slice(),
        &[0x04, 0x03, 0x02, 0x01, 0x08, 0x07, 0x06, 0x05]
    );
}

#[test]
fn root_address_pads_to_eight_bytes_then_appends_the_gpu_address() {
    let a = RootArgs::default()
        .constants(&[0xAABB_CCDD])
        .address(0x1122_3344_5566_7788);
    assert_eq!(a.len(), 16);
    assert_eq!(&a[0..4], &[0xDD, 0xCC, 0xBB, 0xAA]);
    assert_eq!(&a[4..8], &[0, 0, 0, 0]);
    assert_eq!(
        &a[8..16],
        &[0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]
    );
}

#[test]
fn root_address_on_an_empty_buffer_is_just_the_address() {
    let a = RootArgs::default().address(1);
    assert_eq!(a.len(), 8);
    assert_eq!(&a[..], &[1, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn root_share_with_reuses_the_allocation_when_bytes_match() {
    let a = RootArgs::default().constants(&[1, 2]);
    let b = RootArgs::default().constants(&[1, 2]).share_with(&a);
    assert!(std::rc::Rc::ptr_eq(&a.0, &b.0));
    let c = RootArgs::default().constants(&[3]).share_with(&a);
    assert!(!std::rc::Rc::ptr_eq(&a.0, &c.0));
}
