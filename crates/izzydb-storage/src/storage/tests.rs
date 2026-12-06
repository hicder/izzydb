use izzydb_core::config::RowId;
use super::*;
use crate::codec::row_key;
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
fn merge_ssts_are_visible_through_pinned_reads_and_compaction() {
    use std::collections::BTreeMap;

    use crate::codec::{
        RowView, SegPosting, column_key, encode_posting_patch, encode_present_attr_key, encode_row,
        encode_row_patch, make_posting_key,
    };
    use crate::column::{ColumnBlockBuilder, ColumnBlockView, encode_column_block_patch};
    use izzydb_core::schema::{AttributeType, AttributeValue, Attributes};

    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::without_vectors().with_attribute("score", AttributeType::Int, true);
    let (storage, _, _) = Storage::open(dir.path(), &cfg).unwrap();
    let schema = CollectionSchema::from_config(&cfg).unwrap();
    let attr = schema.get_by_name("score").unwrap().id;
    let row = RowId::new(0, 1);
    let column = column_key(0, attr, 0);
    let posting = make_posting_key(&encode_present_attr_key(attr), 0);
    let old = AttributeValue::Int(10);
    let new = AttributeValue::Int(42);

    let mut block = ColumnBlockBuilder::new(AttributeType::Int);
    block.set_attr_value(1, &old).unwrap();
    let mut batch = storage.new_batch();
    batch.put_row_bytes(
        row,
        &encode_row(&schema, &Attributes::from([("score".into(), old)]), false).unwrap(),
    );
    batch.put_column_block(&column, &block.encode());
    batch.put_attr_posting(&posting, &SegPosting::encode_sorted_locals(&[1]).unwrap());
    storage.write_batch(batch).unwrap();

    let patches = [
        (
            CF_ROWS,
            row_key(row).to_vec(),
            encode_row_patch(&BTreeMap::from([(attr, new.clone())]), &schema).unwrap(),
        ),
        (
            CF_COLUMNS,
            column.to_vec(),
            encode_column_block_patch(
                AttributeType::Int,
                false,
                &BTreeMap::from([(1, new.clone())]),
            )
            .unwrap(),
        ),
        (
            CF_ATTR_POSTINGS,
            posting.clone(),
            encode_posting_patch(&[2].into_iter().collect(), &[1].into_iter().collect()),
        ),
    ];
    let staging = TempDir::new().unwrap();
    for (cf, key, patch) in patches {
        let path = staging.path().join(format!("{cf}.sst"));
        let opts = storage.cf_options(cf).unwrap();
        let mut writer = SstFileWriter::create(&opts);
        writer.open(&path).unwrap();
        writer.merge(key, patch).unwrap();
        writer.finish().unwrap();
        storage.ingest_sst_files(cf, &[path]).unwrap();
    }

    let check = || {
        let bytes = storage.get_row_bytes_pinned(row).unwrap().unwrap();
        assert_eq!(
            RowView::parse(&bytes).unwrap().decode_field(attr).unwrap(),
            Some(new.clone())
        );
        let rows = storage.multi_get_row_bytes_pinned(&[row]).unwrap();
        assert_eq!(rows[0].as_deref(), Some(bytes.as_ref()));
        let columns = storage
            .multi_get_column_blocks_pinned(&[(0, attr, 0)], true)
            .unwrap();
        assert_eq!(
            ColumnBlockView::parse(columns[0].as_deref().unwrap())
                .unwrap()
                .decode_attr_value(1)
                .unwrap(),
            new
        );
        assert_eq!(
            storage
                .get_attr_posting(&posting)
                .unwrap()
                .unwrap()
                .into_bitmap()
                .into_iter()
                .collect::<Vec<_>>(),
            vec![2]
        );
    };
    check();
    storage.compact_range_all().unwrap();
    check();
}
