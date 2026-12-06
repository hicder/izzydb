use izzydb_core::schema::{AttributeType, AttributeValue};

use super::*;

#[test]
fn column_block_roundtrip_all_types_and_for_widths() {
    // Test Bool (ALL_PRESENT)
    let mut b = ColumnBlockBuilder::new(AttributeType::Bool);
    for i in 0..256u16 {
        b.set_attr_value(i as u8, &AttributeValue::Bool(i % 3 == 0))
            .unwrap();
    }
    let enc = b.encode();
    let view = ColumnBlockView::parse(&enc).unwrap();
    assert_eq!(view.present_count, 256);
    assert_ne!(view.flags & COL_FLAG_ALL_PRESENT, 0);
    for i in 0..256u16 {
        assert_eq!(view.get_bool(i as u8), Some(i % 3 == 0));
    }

    // Test Int FOR widths: 0 (const), 1, 2, 4, 8
    for (min_v, step) in [
        (-500i64, 0i64),
        (-100, 1),
        (10_000, 200),
        (-1_000_000, 100_000),
        (i64::MIN / 2, (i64::MAX / 256)),
    ] {
        let mut b = ColumnBlockBuilder::new(AttributeType::Int);
        for i in 0..256u16 {
            if i % 7 != 0 {
                b.set_attr_value(i as u8, &AttributeValue::Int(min_v + (i as i64) * step))
                    .unwrap();
            }
        }
        let enc = b.encode();
        let view = ColumnBlockView::parse(&enc).unwrap();
        for i in 0..256u16 {
            let expect = (i % 7 != 0).then_some(min_v + (i as i64) * step);
            assert_eq!(view.get_i64(i as u8), expect);
        }
    }

    // Test Uint FOR widths
    for (min_v, step) in [(42u64, 0u64), (10, 1), (0, 250), (1, 100_000), (0, u64::MAX / 256)] {
        let mut b = ColumnBlockBuilder::new(AttributeType::Uint);
        for i in 0..200u16 {
            if i % 5 != 0 {
                b.set_attr_value(i as u8, &AttributeValue::Uint(min_v + (i as u64) * step))
                    .unwrap();
            }
        }
        let enc = b.encode();
        let view = ColumnBlockView::parse(&enc).unwrap();
        for i in 0..256u16 {
            let expect = (i < 200 && i % 5 != 0).then_some(min_v + (i as u64) * step);
            assert_eq!(view.get_u64(i as u8), expect);
        }
    }

    // Test Float preserving -0.0 and NaN/arbitrary bits
    let mut b = ColumnBlockBuilder::new(AttributeType::Float);
    b.set_attr_value(0, &AttributeValue::Float(-0.0)).unwrap();
    b.set_attr_value(1, &AttributeValue::Float(0.0)).unwrap();
    b.set_attr_value(5, &AttributeValue::Float(3.5)).unwrap();
    let enc = b.encode();
    let view = ColumnBlockView::parse(&enc).unwrap();
    assert_eq!(view.get_f64(0).unwrap().to_bits(), (-0.0f64).to_bits());
    assert_eq!(view.get_f64(1).unwrap().to_bits(), 0.0f64.to_bits());
    assert_eq!(view.get_f64(2), None);
    assert_eq!(view.get_f64(5), Some(3.5));

    // Test String + arrays
    let mut bs = ColumnBlockBuilder::new(AttributeType::String);
    bs.set_attr_value(2, &AttributeValue::String("alpha".into()))
        .unwrap();
    bs.set_attr_value(10, &AttributeValue::String(String::new()))
        .unwrap();
    let enc = bs.encode();
    let vs = ColumnBlockView::parse(&enc).unwrap();
    assert_eq!(vs.get_str(0), None);
    assert_eq!(vs.get_str(2), Some(b"alpha".as_slice()));
    assert_eq!(vs.get_str(10), Some(b"".as_slice()));

    let mut bia = ColumnBlockBuilder::new(AttributeType::IntArray);
    bia.set_attr_value(3, &AttributeValue::IntArray(vec![-1, 0, 42]))
        .unwrap();
    bia.set_attr_value(7, &AttributeValue::IntArray(Vec::new()))
        .unwrap();
    let enc = bia.encode();
    let via = ColumnBlockView::parse(&enc).unwrap();
    assert_eq!(
        via.decode_attr_value(3).unwrap(),
        AttributeValue::IntArray(vec![-1, 0, 42])
    );
    assert_eq!(
        via.decode_attr_value(7).unwrap(),
        AttributeValue::IntArray(Vec::new())
    );

    let mut bsa = ColumnBlockBuilder::new(AttributeType::StringArray);
    bsa.set_attr_value(1, &AttributeValue::StringArray(vec!["x".into(), "".into(), "yz".into()]))
        .unwrap();
    let enc = bsa.encode();
    let vsa = ColumnBlockView::parse(&enc).unwrap();
    assert_eq!(
        vsa.decode_attr_value(1).unwrap(),
        AttributeValue::StringArray(vec!["x".into(), "".into(), "yz".into()])
    );
    assert_eq!(vsa.decode_attr_value(0).unwrap(), AttributeValue::Null);
}

fn sample_value(ty: AttributeType, i: u32) -> AttributeValue {
    match ty {
        AttributeType::Bool => AttributeValue::Bool(i.is_multiple_of(2)),
        AttributeType::Int => AttributeValue::Int(i as i64 - 40),
        AttributeType::Uint => AttributeValue::Uint(i as u64 * 3),
        AttributeType::Float => AttributeValue::Float(i as f64 / 4.0),
        AttributeType::String => AttributeValue::String(format!("s{i}")),
        AttributeType::IntArray => AttributeValue::IntArray(vec![i as i64, -(i as i64)]),
        AttributeType::UintArray => AttributeValue::UintArray(vec![i as u64; 3]),
        AttributeType::StringArray => {
            AttributeValue::StringArray(vec![format!("a{i}"), String::new(), "z".into()])
        }
    }
}

const ALL_TYPES: [AttributeType; 8] = [
    AttributeType::Bool,
    AttributeType::Int,
    AttributeType::Uint,
    AttributeType::Float,
    AttributeType::String,
    AttributeType::IntArray,
    AttributeType::UintArray,
    AttributeType::StringArray,
];

#[test]
fn empty_column_block_roundtrips_for_all_types() {
    for ty in ALL_TYPES {
        let enc = ColumnBlockBuilder::new(ty).encode();
        let view = ColumnBlockView::parse(&enc).unwrap();
        assert_eq!(view.present_count, 0, "{ty:?}");
        for slot in [0u8, 1, 127, 255] {
            assert!(!view.is_present(slot));
            assert_eq!(view.decode_attr_value(slot).unwrap(), AttributeValue::Null);
        }
    }
}

#[test]
fn column_patch_encode_decode_roundtrip_all_types() {
    for ty in ALL_TYPES {
        let mut p = ColumnBlockPatch::new(ColumnPatchMode::Patch, ty);
        p.set(200, sample_value(ty, 5));
        p.set(3, sample_value(ty, 9));
        p.set(17, AttributeValue::Null);
        let dec = ColumnBlockPatch::decode(&p.encode()).unwrap();
        assert_eq!(dec, p, "{ty:?}");
        assert_eq!(dec.updates.iter().map(|u| u.0).collect::<Vec<_>>(), vec![3, 17, 200]);
    }
    assert!(ColumnBlockPatch::decode(&[]).is_err());
    assert!(ColumnBlockPatch::decode(&[1, 0, 2, 0, 1, 0]).is_err());
}

fn base_block(ty: AttributeType) -> Vec<u8> {
    let mut b = ColumnBlockBuilder::new(ty);
    for slot in (0..=255u32).step_by(5) {
        b.set_attr_value(slot as u8, &sample_value(ty, slot)).unwrap();
    }
    b.encode()
}

#[test]
fn column_patch_full_merge_overlay_clear_and_replace() {
    for ty in ALL_TYPES {
        let base = base_block(ty);

        // Patch mode: overwrite slot 5, add slot 6, clear slot 10; the rest is inherited.
        let mut p = ColumnBlockPatch::new(ColumnPatchMode::Patch, ty);
        p.set(5, sample_value(ty, 99));
        p.set(6, sample_value(ty, 100));
        p.set(10, AttributeValue::Null);
        let merged = full_merge_column_blocks(Some(&base), [p.encode().as_slice()]).unwrap();
        let view = ColumnBlockView::parse(&merged).unwrap();
        assert_eq!(view.decode_attr_value(5).unwrap(), sample_value(ty, 99), "{ty:?}");
        assert_eq!(view.decode_attr_value(6).unwrap(), sample_value(ty, 100));
        assert!(!view.is_present(10));
        assert_eq!(view.decode_attr_value(15).unwrap(), sample_value(ty, 15));
        assert_eq!(view.present_count, 52 + 1 - 1);

        // Replace mode: unlisted slots become Null.
        let mut r = ColumnBlockPatch::new(ColumnPatchMode::Replace, ty);
        r.set(1, sample_value(ty, 1));
        let merged = full_merge_column_blocks(Some(&base), [r.encode().as_slice()]).unwrap();
        let view = ColumnBlockView::parse(&merged).unwrap();
        assert_eq!(view.present_count, 1);
        assert_eq!(view.decode_attr_value(1).unwrap(), sample_value(ty, 1));

        // Clearing every slot yields a valid, empty block (FullMerge cannot delete the key).
        let mut clear = ColumnBlockPatch::new(ColumnPatchMode::Replace, ty);
        clear.updates.clear();
        let merged = full_merge_column_blocks(Some(&base), [clear.encode().as_slice()]).unwrap();
        assert_eq!(ColumnBlockView::parse(&merged).unwrap().present_count, 0);

        // No base block.
        let merged = full_merge_column_blocks(None, [p.encode().as_slice()]).unwrap();
        assert_eq!(ColumnBlockView::parse(&merged).unwrap().present_count, 2);
    }
}

#[test]
fn column_patch_partial_merge_matches_sequential_full_merge() {
    let ty = AttributeType::Int;
    let base = base_block(ty);
    let mut p1 = ColumnBlockPatch::new(ColumnPatchMode::Patch, ty);
    p1.set(5, AttributeValue::Int(1));
    p1.set(7, AttributeValue::Int(2));
    let mut p2 = ColumnBlockPatch::new(ColumnPatchMode::Replace, ty);
    p2.set(7, AttributeValue::Int(3));
    p2.set(8, AttributeValue::Int(4));
    let mut p3 = ColumnBlockPatch::new(ColumnPatchMode::Patch, ty);
    p3.set(8, AttributeValue::Null);
    p3.set(9, AttributeValue::Int(5));
    let (e1, e2, e3) = (p1.encode(), p2.encode(), p3.encode());

    let direct = full_merge_column_blocks(Some(&base), [e1.as_slice(), e2.as_slice(), e3.as_slice()]).unwrap();
    let p12 = partial_merge_column_blocks([e1.as_slice(), e2.as_slice()]).unwrap();
    let p23 = partial_merge_column_blocks([e2.as_slice(), e3.as_slice()]).unwrap();
    assert_eq!(
        ColumnBlockPatch::decode(&p12).unwrap().mode,
        ColumnPatchMode::Replace
    );
    let left = full_merge_column_blocks(Some(&base), [p12.as_slice(), e3.as_slice()]).unwrap();
    let right = full_merge_column_blocks(Some(&base), [e1.as_slice(), p23.as_slice()]).unwrap();
    assert_eq!(left, direct);
    assert_eq!(right, direct);

    let view = ColumnBlockView::parse(&direct).unwrap();
    assert_eq!(view.present_count, 2); // slots 7 and 9 only (Replace dropped the base)
    assert_eq!(view.decode_attr_value(7).unwrap(), AttributeValue::Int(3));
    assert_eq!(view.decode_attr_value(9).unwrap(), AttributeValue::Int(5));
}
