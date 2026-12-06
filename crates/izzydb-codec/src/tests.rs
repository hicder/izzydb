use super::*;
use izzydb_core::config::{DistanceMetric, ROW_BLOCK_SIZE, RowId, TreeConfig};
use izzydb_core::filter::Filter;
use izzydb_core::schema::{
    AttributeType, AttributeValue, Attributes, CollectionConfig, CollectionSchema,
};
use roaring::RoaringBitmap;

#[test]
fn key_ordering_and_splitting() {
    // row_key order == RowId order
    let rows = [
        RowId::new(0, 0),
        RowId::new(0, 255),
        RowId::new(0, 256),
        RowId::new(1, 0),
        RowId::new(u32::MAX, 10),
    ];
    let rkeys: Vec<[u8; 8]> = rows.iter().map(|&r| row_key(r)).collect();
    for w in rkeys.windows(2) {
        assert!(w[0] < w[1]);
    }
    for (&r, &k) in rows.iter().zip(rkeys.iter()) {
        assert_eq!(decode_row_key(&k).unwrap(), r);
    }

    // posting_key for (attr, tag, val) scans segments ascending, even with embedded 0x00 in strings
    let s = "a\0b\0c";
    let mut val_bytes = Vec::new();
    encode_str_ordered(s.as_bytes(), &mut val_bytes);
    let pk1 = posting_key(7, TAG_STRING, &val_bytes, 2);
    let pk2 = posting_key(7, TAG_STRING, &val_bytes, 10);
    assert!(pk1 < pk2);
    let (pre1, seg1) = split_posting_key(&pk1).unwrap();
    let (pre2, seg2) = split_posting_key(&pk2).unwrap();
    assert_eq!(seg1, 2);
    assert_eq!(seg2, 10);
    assert_eq!(pre1, pre2);
    let (a, tag, vb, seg) = split_posting_key_parts(&pk1).unwrap();
    assert_eq!((a, tag, seg), (7, TAG_STRING, 2));
    assert_eq!(decode_str_ordered(vb).unwrap(), s);
}

#[test]
fn fixed_codecs_roundtrip_and_corruption() {
    let m = Manifest {
        open_segment: Some(3),
        next_segment_id: 4,
        seal_rows: 65_536,
        live_rows: 1000,
        total_rows: 1200,
    };
    assert_eq!(Manifest::decode(&m.encode()).unwrap(), m);
    let m2 = Manifest::new(1024);
    assert_eq!(Manifest::decode(&m2.encode()).unwrap(), m2);

    let sm = SegmentMeta {
        state: SegmentState::Forwarding,
        flags: SEG_FLAG_HAS_COLUMNS | SEG_FLAG_HAS_VECTORS,
        row_count: 500,
        deleted_count: 100,
        forward_target: 9,
        forward_base: 42,
        forwarded_at_epoch: 7,
        created_seq: 111,
        sealed_seq: 222,
    };
    assert_eq!(SegmentMeta::decode(&sm.encode()).unwrap(), sm);

    let mut ze = ZoneEntry::singleton(b"hello");
    assert!(ze.widen(b"alpha"));
    assert!(ze.widen(b"zeta"));
    assert!(!ze.widen(b"mid"));
    assert_eq!(ZoneEntry::decode(&ze.encode()).unwrap(), ze);

    let mut block = [0u64; ROW_BLOCK_SIZE];
    block[0] = 11;
    block[255] = u64::MAX;
    let enc_b = encode_doc_id_block(&block);
    assert_eq!(enc_b.len(), DOC_ID_BLOCK_BYTES);
    assert_eq!(*decode_doc_id_block(&enc_b).unwrap(), block);

    // Random / invalid lengths rejected
    for bad_len in [0usize, 1, 5, 31, 33, 43, 45, 2047, 2049] {
        let buf = vec![0u8; bad_len];
        assert!(Manifest::decode(&buf).is_err());
        assert!(SegmentMeta::decode(&buf).is_err());
        assert!(decode_doc_id_block(&buf).is_err());
    }
    assert!(ZoneEntry::decode(&[0u8; 3]).is_err());
    assert!(ZoneEntry::decode(&ZoneEntry { min: vec![b'z'], max: vec![b'a'] }.encode()).is_err());
}

#[test]
fn seg_posting_roundtrip_sparse_and_roaring() {
    let mut sp = SegPosting::default();
    for i in 0..32u32 {
        sp.insert(i * 1000);
    }
    let b1 = sp.encode().unwrap();
    assert_eq!(b1[0], SEG_POSTING_SPARSE);
    assert_eq!(SegPosting::decode(&b1).unwrap(), sp);

    let mut bm = RoaringBitmap::new();
    SegPostingView::parse(&b1).unwrap().or_into(&mut bm).unwrap();
    assert_eq!(&bm, sp.as_bitmap());

    sp.insert(99_999);
    let b2 = sp.encode().unwrap();
    assert_eq!(b2[0], SEG_POSTING_ROARING);
    assert_eq!(SegPosting::decode(&b2).unwrap(), sp);

    // Unsorted sparse payload rejected
    let mut bad = vec![SEG_POSTING_SPARSE];
    bad.extend_from_slice(&5u32.to_le_bytes());
    bad.extend_from_slice(&5u32.to_le_bytes());
    assert!(SegPostingView::parse(&bad).is_err());
}

#[test]
fn row_view_v3_roundtrip() {
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared))
        .with_attribute("tag", AttributeType::String, true)
        .with_attribute("score", AttributeType::Float, true)
        .with_attribute("pop", AttributeType::Float, true);
    let schema = CollectionSchema::from_config(&cfg).unwrap();

    let mut attrs = Attributes::new();
    attrs.insert("tag".into(), "alpha".into());
    attrs.insert("score".into(), 3.5f64.into());
    attrs.insert("pop".into(), 99.0f64.into());

    let bytes = encode_row(&schema, &attrs, true).unwrap();
    let view = RowView::parse(&bytes).unwrap();
    assert!(view.has_vector());
    assert_eq!(view.len(), 3);

    let decoded = decode_row_attributes(&schema, &bytes).unwrap();
    assert_eq!(decoded.get("pop"), Some(&AttributeValue::Float(99.0)));
    assert_eq!(decoded.get("tag"), Some(&AttributeValue::String("alpha".into())));
    assert_eq!(
        view.get_numeric_f64(schema.get_by_name("score").unwrap().id).unwrap(),
        Some(3.5)
    );
    assert!(
        view.matches_filter(
            &schema,
            &Filter::Eq("tag".into(), "alpha".into()),
            &mut |_, _, _, _, _| false
        )
        .unwrap()
    );
}

fn patch_test_schema() -> CollectionSchema {
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared))
        .with_attribute("a", AttributeType::Int, true)
        .with_attribute("b", AttributeType::String, true)
        .with_attribute("c", AttributeType::StringArray, true)
        .with_attribute("d", AttributeType::Float, false)
        .with_attribute("e", AttributeType::Bool, true);
    CollectionSchema::from_config(&cfg).unwrap()
}

fn row_attrs(schema: &CollectionSchema, bytes: &[u8]) -> Attributes {
    let view = RowView::parse(bytes).unwrap();
    let mut out = Attributes::new();
    for e in schema.entries() {
        if let Some(v) = view.decode_field(e.id).unwrap()
            && !matches!(v, AttributeValue::Null)
        {
            out.insert(e.name.clone(), v);
        }
    }
    out
}

#[test]
fn row_patch_full_merge_sets_clears_and_preserves_flags() {
    let schema = patch_test_schema();
    let mut base_attrs = Attributes::new();
    base_attrs.insert("a".into(), AttributeValue::Int(1));
    base_attrs.insert("b".into(), AttributeValue::String("x".into()));
    base_attrs.insert("c".into(), AttributeValue::StringArray(vec!["p".into(), "q".into()]));
    let base = encode_row(&schema, &base_attrs, true).unwrap();

    let mut patch_attrs = Attributes::new();
    patch_attrs.insert("a".into(), AttributeValue::Int(7)); // overwrite
    patch_attrs.insert("b".into(), AttributeValue::Null); // clear
    patch_attrs.insert("d".into(), AttributeValue::Float(2.5)); // new attr (sorts after existing)
    patch_attrs.insert("e".into(), AttributeValue::Bool(true));
    let patch = encode_row_patch(&schema, &patch_attrs).unwrap();

    let merged = full_merge_row_patches(Some(&base), [patch.as_slice()]).unwrap();
    let view = RowView::parse(&merged).unwrap();
    assert!(view.has_vector(), "ROW_FLAG_HAS_VECTOR must survive the merge");

    let mut expect = Attributes::new();
    expect.insert("a".into(), AttributeValue::Int(7));
    expect.insert("c".into(), AttributeValue::StringArray(vec!["p".into(), "q".into()]));
    expect.insert("d".into(), AttributeValue::Float(2.5));
    expect.insert("e".into(), AttributeValue::Bool(true));
    assert_eq!(row_attrs(&schema, &merged), expect);

    // Equivalent to encoding the expected attributes directly.
    assert_eq!(merged, encode_row(&schema, &expect, true).unwrap());
}

#[test]
fn row_patch_without_base_and_partial_merge_associativity() {
    let schema = patch_test_schema();
    let mk = |pairs: &[(&str, AttributeValue)]| {
        let mut m = Attributes::new();
        for (k, v) in pairs {
            m.insert((*k).into(), v.clone());
        }
        encode_row_patch(&schema, &m).unwrap()
    };
    let p1 = mk(&[("a", AttributeValue::Int(1)), ("b", AttributeValue::String("one".into()))]);
    let p2 = mk(&[("a", AttributeValue::Int(2)), ("e", AttributeValue::Bool(false))]);
    let p3 = mk(&[("b", AttributeValue::Null), ("c", AttributeValue::StringArray(vec![]))]);

    // No base row: starts empty, no vector flag, Null patch entries drop out.
    let direct = full_merge_row_patches(None, [p1.as_slice(), p2.as_slice(), p3.as_slice()]).unwrap();
    assert!(!RowView::parse(&direct).unwrap().has_vector());
    let mut expect = Attributes::new();
    expect.insert("a".into(), AttributeValue::Int(2));
    expect.insert("c".into(), AttributeValue::StringArray(vec![]));
    expect.insert("e".into(), AttributeValue::Bool(false));
    assert_eq!(row_attrs(&schema, &direct), expect);

    // Partial(p1,p2) + p3 and p1 + Partial(p2,p3) both equal the direct fold, and the partial
    // result keeps the Null clear so a later full merge still removes the base field.
    let p12 = partial_merge_row_patches([p1.as_slice(), p2.as_slice()]).unwrap();
    let p23 = partial_merge_row_patches([p2.as_slice(), p3.as_slice()]).unwrap();
    let left = full_merge_row_patches(None, [p12.as_slice(), p3.as_slice()]).unwrap();
    let right = full_merge_row_patches(None, [p1.as_slice(), p23.as_slice()]).unwrap();
    assert_eq!(left, direct);
    assert_eq!(right, direct);

    let mut base_attrs = Attributes::new();
    base_attrs.insert("b".into(), AttributeValue::String("base".into()));
    let base = encode_row(&schema, &base_attrs, false).unwrap();
    let via_partial = full_merge_row_patches(Some(&base), [p23.as_slice()]).unwrap();
    assert!(!row_attrs(&schema, &via_partial).contains_key("b"));
}

#[test]
fn row_patch_rejects_corrupt_operands() {
    assert!(full_merge_row_patches(None, [&[][..]]).is_err());
    assert!(full_merge_row_patches(None, [&[9u8, 0, 0][..]]).is_err());
    // count = 1 but directory missing
    assert!(full_merge_row_patches(None, [&[1u8, 1, 0][..]]).is_err());
}

#[test]
fn seg_posting_patch_merge_cases() {
    let base = SegPosting::from_locals(&[1, 2, 3]).encode().unwrap();
    let add5_rem2 = SegPostingPatch::new([5], [2]).encode();
    let merged = full_merge_postings(Some(&base), [add5_rem2.as_slice()]).unwrap();
    assert_eq!(
        SegPosting::decode(&merged).unwrap().into_bitmap().iter().collect::<Vec<_>>(),
        vec![1, 3, 5]
    );

    // Sparse -> Roaring transition and back.
    let many: Vec<u32> = (100..140).collect();
    let big = SegPostingPatch::new(many.clone(), []).encode();
    let grown = full_merge_postings(Some(&base), [big.as_slice()]).unwrap();
    assert_eq!(grown[0], SEG_POSTING_ROARING);
    let shrink = SegPostingPatch::new([], many).encode();
    let shrunk = full_merge_postings(Some(&grown), [shrink.as_slice()]).unwrap();
    assert_eq!(shrunk[0], SEG_POSTING_SPARSE);

    // add then remove cancels; partial merge keeps last writer per local.
    let add7 = SegPostingPatch::new([7], []).encode();
    let rem7 = SegPostingPatch::new([], [7]).encode();
    let both = partial_merge_postings([add7.as_slice(), rem7.as_slice()]).unwrap();
    let decoded = SegPostingPatch::decode(&both).unwrap();
    assert_eq!(decoded, SegPostingPatch { add: vec![], rem: vec![7] });
    let direct = full_merge_postings(Some(&base), [add7.as_slice(), rem7.as_slice()]).unwrap();
    let via = full_merge_postings(Some(&base), [both.as_slice()]).unwrap();
    assert_eq!(direct, via);

    // Everything removed encodes as an empty posting that parses as zero matches.
    let rem_all = SegPostingPatch::new([], [1, 2, 3]).encode();
    let empty = full_merge_postings(Some(&base), [rem_all.as_slice()]).unwrap();
    assert!(SegPosting::decode(&empty).unwrap().is_empty());
    assert_eq!(SegPostingView::parse(&empty).unwrap().count().unwrap(), 0);

    // No base value.
    let fresh = full_merge_postings(None, [add7.as_slice()]).unwrap();
    assert_eq!(SegPosting::decode(&fresh).unwrap().into_bitmap().len(), 1);
}
