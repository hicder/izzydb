use super::*;
use crate::codec::row_key;
use izzydb_core::schema::CollectionSchema;
use izzydb_core::config::{DistanceMetric, RowId, TreeConfig};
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
fn test_merge_operators_patch_rows_columns_and_postings() {
    use crate::codec::{SegPosting, SegPostingPatch, column_key, encode_row, encode_row_patch};
    use izzydb_core::schema::{AttributeType, AttributeValue, Attributes, CollectionSchema};
    use crate::column::{ColumnBlockBuilder, ColumnBlockPatch};

    let dir = TempDir::new().unwrap();
    let sst_dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::without_vectors()
        .with_attribute("name", AttributeType::String, true)
        .with_attribute("score", AttributeType::Int, true);
    let schema = CollectionSchema::from_config(&cfg).unwrap();
    let (storage, _m, _a) = Storage::open(dir.path(), &cfg).unwrap();
    storage.put_schema(&schema).unwrap();

    let row = RowId::new(0, 5);
    let mut attrs = Attributes::new();
    attrs.insert("name".into(), AttributeValue::String("alpha".into()));
    attrs.insert("score".into(), AttributeValue::Int(1));
    let base_row = encode_row(&schema, &attrs, false).unwrap();

    // Base row + column block + posting via a normal batch.
    let mut batch = storage.new_batch();
    batch.put_row_bytes(row, &base_row);
    let score_id = schema.get_by_name("score").unwrap().id;
    let name_id = schema.get_by_name("name").unwrap().id;
    let mut col_builder = ColumnBlockBuilder::new(AttributeType::Int);
    col_builder
        .set_attr_value(5, &AttributeValue::Int(1))
        .unwrap();
    batch.put_column_block(
        &column_key(0, score_id, 0),
        &col_builder.encode(),
    );
    let posting_key =
        crate::codec::posting_key(score_id, 2, &1i64.to_be_bytes(), 0);
    storage.write_batch(batch).unwrap();

    // 1) RowPatch via WriteBatch::merge_cf.
    let row_patch = encode_row_patch(&[
        (score_id, AttributeValue::Int(42)),
        (name_id, AttributeValue::Null),
    ])
    .unwrap();
    let mut batch = storage.new_batch();
    batch.merge_row(row, &row_patch);
    storage.write_batch(batch).unwrap();
    let merged = storage.get_row_bytes(row).unwrap().unwrap();
    let decoded = crate::codec::decode_row_attributes(&schema, &merged).unwrap();
    assert_eq!(decoded.get("score"), Some(&AttributeValue::Int(42)));
    assert!(!decoded.contains_key("name"));

    // 2) ColumnBlockPatch via SstFileWriter::merge + ingest.
    let col_patch =
        ColumnBlockPatch::patch(AttributeType::Int, &[(5, AttributeValue::Int(42))])
            .encode()
            .unwrap();
    let sst_path = sst_dir.path().join("col_patch.sst");
    {
        let opts = storage.cf_options(CF_COLUMNS).unwrap();
        let mut writer = SstFileWriter::create(&opts);
        writer.open(&sst_path).unwrap();
        writer
            .merge(column_key(0, score_id, 0), col_patch)
            .unwrap();
        writer.finish().unwrap();
    }
    storage.ingest_sst_files(CF_COLUMNS, std::slice::from_ref(&sst_path)).unwrap();
    let block = storage
        .get_column_block_pinned(0, score_id, 0)
        .unwrap()
        .unwrap()
        .to_vec();
    let view = crate::column::ColumnBlockView::parse(&block).unwrap();
    assert_eq!(view.get_i64(5), Some(42));

    // 3) SegPostingPatch via WriteBatch::merge_cf (no base posting yet).
    let patch = SegPostingPatch::new([5], []).encode();
    let mut batch = storage.new_batch();
    batch.merge_attr_posting(&posting_key, &patch);
    storage.write_batch(batch).unwrap();
    let posting = storage.get_attr_posting(&posting_key).unwrap().unwrap();
    assert_eq!(posting.as_bitmap(), &SegPosting::from_locals(&[5]).as_bitmap().clone());

    // 4) Compaction folds merge operands into base values; reads stay identical.
    storage.compact_range_all().unwrap();
    let merged = storage.get_row_bytes(row).unwrap().unwrap();
    let decoded = crate::codec::decode_row_attributes(&schema, &merged).unwrap();
    assert_eq!(decoded.get("score"), Some(&AttributeValue::Int(42)));
    let block = storage
        .get_column_block_pinned(0, score_id, 0)
        .unwrap()
        .unwrap()
        .to_vec();
    let view = crate::column::ColumnBlockView::parse(&block).unwrap();
    assert_eq!(view.get_i64(5), Some(42));
    let posting = storage.get_attr_posting(&posting_key).unwrap().unwrap();
    assert!(posting.as_bitmap().contains(5));
}

#[test]
fn test_tagged_leading_seg_filter_covers_all_slab_tags() {
    use std::sync::Arc;

    use rocksdb::compaction_filter::{CompactionFilter, Decision};
    use roaring::RoaringBitmap;

    use super::compaction_filter::{OrphanCompactionFilter, OrphanFilterKind};
    use crate::codec::{
        SLAB_DOC_IDS_TAG, SLAB_OPEN_VECTORS_TAG, SLAB_VECTOR_CHUNKS_TAG, doc_id_block_key,
        open_vector_key, slab_seg_range, vector_chunk_key,
    };

    let mut dropped = RoaringBitmap::new();
    dropped.insert(4);
    let mut filter = OrphanCompactionFilter {
        kind: OrphanFilterKind::TaggedLeadingSeg,
        dropped: Arc::new(dropped),
    };

    let keys = [
        (SLAB_DOC_IDS_TAG, doc_id_block_key(4, 0)),
        (SLAB_VECTOR_CHUNKS_TAG, vector_chunk_key(4, 0)),
        (SLAB_OPEN_VECTORS_TAG, open_vector_key(RowId::new(4, 7))),
    ];
    for (tag, key) in keys {
        assert!(matches!(filter.filter(0, &key, &[]), Decision::Remove));
        let (lo, hi) = slab_seg_range(tag, 4).unwrap();
        assert!(lo.as_slice() <= key.as_slice() && key.as_slice() < hi.as_slice());
    }

    // Non-dropped segments and malformed/short keys are kept.
    assert!(matches!(
        filter.filter(0, &doc_id_block_key(3, 0), &[]),
        Decision::Keep
    ));
    assert!(matches!(
        filter.filter(0, &vector_chunk_key(5, 9), &[]),
        Decision::Keep
    ));
    assert!(matches!(
        filter.filter(0, &open_vector_key(RowId::new(5, 0)), &[]),
        Decision::Keep
    ));
    assert!(matches!(
        filter.filter(0, &[SLAB_DOC_IDS_TAG], &[]),
        Decision::Keep
    ));
    assert!(matches!(filter.filter(0, &[], &[]), Decision::Keep));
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
