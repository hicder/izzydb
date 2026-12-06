use super::*;
use crate::codec::row_key;
use izzydb_core::config::RowId;
use izzydb_core::schema::CollectionSchema;
use izzydb_core::config::{DistanceMetric, TreeConfig};
use rocksdb::SstFileWriter;
use tempfile::TempDir;

#[test]
fn test_sst_ingest_and_bulk_import_marker() {
    let dir = TempDir::new().unwrap();
    let sst_dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared));

    let storage = Storage::open_for_bulk_ingest(dir.path(), &cfg).unwrap();
    storage.put_bulk_import_marker(42).unwrap();
    assert!(storage.has_bulk_import_marker().unwrap());

    let sst_path = sst_dir.path().join("rows.sst");
    {
        let opts = storage.cf_options(CF_ROWS).unwrap();
        let mut writer = SstFileWriter::create(&opts);
        writer.open(&sst_path).unwrap();
        writer.put(row_key(RowId::new(0, 10)), b"row-10").unwrap();
        writer.put(row_key(RowId::new(0, 20)), b"row-20").unwrap();
        writer.finish().unwrap();
    }
    storage
        .ingest_cf(CF_ROWS, std::slice::from_ref(&sst_path))
        .unwrap();
    drop(storage);

    assert!(matches!(
        Storage::open(dir.path(), &cfg),
        Err(TreeError::CorruptedData(msg)) if msg.contains("incomplete bulk import")
    ));

    {
        let block_cache = default_sst_block_cache();
        let raw = Storage::open_raw(dir.path(), 4, &block_cache, &cfg).unwrap();
        raw.clear_bulk_import_marker().unwrap();
    }
    let (reopened, _manifest, _ann) = Storage::open(dir.path(), &cfg).unwrap();
    assert_eq!(
        reopened.get_row_bytes(RowId::new(0, 10)).unwrap().as_deref(),
        Some(b"row-10".as_slice())
    );
    assert_eq!(
        reopened.get_row_bytes(RowId::new(0, 20)).unwrap().as_deref(),
        Some(b"row-20".as_slice())
    );
}

#[test]
fn test_vectorless_collection_open_and_mismatch() {
    let dir = TempDir::new().unwrap();
    let cfg_no_vec = CollectionConfig::without_vectors().with_seal_rows(128);
    let (storage, manifest, ann) = Storage::open(dir.path(), &cfg_no_vec).unwrap();
    assert!(ann.is_none());
    assert_eq!(manifest.seal_rows, 128);
    storage
        .put_schema(&CollectionSchema::from_config(&cfg_no_vec).unwrap())
        .unwrap();
    drop(storage);

    // Reopening vectorless DB with vectors must fail with ConfigMismatch
    let cfg_vec = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared));
    assert!(matches!(
        Storage::open(dir.path(), &cfg_vec),
        Err(TreeError::ConfigMismatch { .. })
    ));
}

#[test]
fn test_merge_operators_via_batch_sst_and_compaction() {
    use crate::codec::{
        RowPatchBuilder, RowView, SegPosting, SegPostingPatch, column_key, posting_key,
    };
    use crate::column::{ColumnBlockBuilder, ColumnBlockPatch, ColumnBlockView, ColumnPatchMode};
    use izzydb_core::schema::{AttributeType, AttributeValue};

    let dir = TempDir::new().unwrap();
    let sst_dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared));
    let (storage, _m, _a) = Storage::open(dir.path(), &cfg).unwrap();

    let row_a = RowId::new(0, 1);
    let row_b = RowId::new(0, 2);
    let col_key = column_key(0, 3, 0);
    let pkey = posting_key(3, 0x02, &[1, 2, 3], 0);

    // Base values via Put.
    let mut base_row = RowPatchBuilder::new();
    base_row.set(1, "x", &AttributeValue::Int(10)).unwrap();
    base_row.set(2, "y", &AttributeValue::Int(20)).unwrap();
    let base_row_bytes = crate::codec::full_merge_row_patches(None, [base_row.encode().as_slice()]).unwrap();
    let mut cb = ColumnBlockBuilder::new(AttributeType::Int);
    cb.set_attr_value(1, &AttributeValue::Int(10)).unwrap();
    cb.set_attr_value(2, &AttributeValue::Int(20)).unwrap();
    let mut batch = storage.new_batch();
    batch.put_row_bytes(row_a, &base_row_bytes);
    batch.put_column_block(&col_key, &cb.encode());
    batch.put_attr_posting(&pkey, &SegPosting::from_locals(&[1, 2]).encode().unwrap());
    storage.write_batch(batch).unwrap();

    // WriteBatch merge operands: patch row a, slot 1 -> 11, slot 2 cleared, posting {1,2} -> {1,9}.
    let mut rp = RowPatchBuilder::new();
    rp.set(1, "x", &AttributeValue::Int(11)).unwrap();
    rp.set(2, "y", &AttributeValue::Null).unwrap();
    let mut cp = ColumnBlockPatch::new(ColumnPatchMode::Patch, AttributeType::Int);
    cp.set(1, AttributeValue::Int(11));
    cp.set(2, AttributeValue::Null);
    let pp = SegPostingPatch::new([9], [2]);
    let mut batch = storage.new_batch();
    batch.merge_row(row_a, &rp.encode());
    batch.merge_column_block(&col_key, &cp.encode());
    batch.merge_attr_posting(&pkey, &pp.encode());
    storage.write_batch(batch).unwrap();

    let check = |storage: &Storage| {
        let row = storage.get_row_bytes(row_a).unwrap().unwrap();
        let view = RowView::parse(&row).unwrap();
        assert_eq!(view.decode_field(1).unwrap(), Some(AttributeValue::Int(11)));
        assert_eq!(view.decode_field(2).unwrap(), None);
        let blk = storage.get_column_block_pinned(0, 3, 0).unwrap().unwrap();
        let cv = ColumnBlockView::parse(&blk).unwrap();
        assert_eq!(cv.decode_attr_value(1).unwrap(), AttributeValue::Int(11));
        assert!(!cv.is_present(2));
        let post = storage.get_attr_posting(&pkey).unwrap().unwrap();
        assert_eq!(post.into_bitmap().iter().collect::<Vec<_>>(), vec![1, 9]);
        // batched multi-get resolves merges too
        let rows = storage.multi_get_row_bytes_pinned(&[row_a]).unwrap();
        assert!(rows[0].is_some());
        let cols = storage.multi_get_column_blocks_pinned(&[(0, 3, 0)], true).unwrap();
        assert!(cols[0].is_some());
    };
    check(&storage);

    // SstFileWriter::merge + ingest onto a key with no base value (row_b) and onto row_a again.
    let sst_path = sst_dir.path().join("rows_merge.sst");
    {
        let opts = storage.cf_options(CF_ROWS).unwrap();
        let mut w = SstFileWriter::create(&opts);
        w.open(&sst_path).unwrap();
        let mut p = RowPatchBuilder::new();
        p.set(5, "z", &AttributeValue::Bool(true)).unwrap();
        w.merge(row_key(row_a), p.encode()).unwrap();
        w.merge(row_key(row_b), p.encode()).unwrap();
        w.finish().unwrap();
    }
    storage.ingest_cf(CF_ROWS, std::slice::from_ref(&sst_path)).unwrap();
    for row in [row_a, row_b] {
        let bytes = storage.get_row_bytes(row).unwrap().unwrap();
        let view = RowView::parse(&bytes).unwrap();
        assert_eq!(view.decode_field(5).unwrap(), Some(AttributeValue::Bool(true)));
    }
    let bytes = storage.get_row_bytes(row_a).unwrap().unwrap();
    assert_eq!(
        RowView::parse(&bytes).unwrap().decode_field(1).unwrap(),
        Some(AttributeValue::Int(11))
    );

    // Compaction folds operands into base values without changing what readers see.
    storage.compact_range_all().unwrap();
    check(&storage);
    let bytes = storage.get_row_bytes(row_a).unwrap().unwrap();
    assert_eq!(
        RowView::parse(&bytes).unwrap().decode_field(5).unwrap(),
        Some(AttributeValue::Bool(true))
    );
}
