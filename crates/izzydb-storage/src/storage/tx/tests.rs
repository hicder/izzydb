use super::*;
use izzydb_core::config::{DistanceMetric, TreeConfig};
use izzydb_core::rowset::Liveness;
use izzydb_core::schema::CollectionConfig;
use tempfile::TempDir;

#[test]
fn test_tx_vectors_id_map_and_segment_snapshot_isolation() {
    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared));
    let (storage, manifest, ann) = Storage::open(dir.path(), &cfg).unwrap();
    let mut cache = HashMap::new();
    let mut leaf_parent = HashMap::new();

    let r0 = RowId::new(0, 0);
    let r1 = RowId::new(0, 1);
    let r2 = RowId::new(0, 2);

    let (manifest, ann) = {
        let mut tx = TxContext::new(&storage, &mut cache, &mut leaf_parent, manifest, ann);
        let mut seg0 = SegmentMeta::new_open(0);
        seg0.row_count = 2;
        tx.put_seg_meta(0, seg0);
        tx.manifest_mut().open_segment = Some(0);
        tx.manifest_mut().next_segment_id = 1;
        tx.manifest_mut().live_rows = 2;
        tx.manifest_mut().total_rows = 2;

        tx.put_id_map(100, r0);
        tx.put_id_map(200, r1);
        tx.set_row_doc_id(r0, 100).unwrap();
        tx.set_row_doc_id(r1, 200).unwrap();
        tx.put_vector(r0, vec![1.0, 1.1, 1.2, 1.3]);
        tx.put_vector(r1, vec![2.0, 2.1, 2.2, 2.3]);
        tx.commit().unwrap()
    };

    let snap1 = storage.segment_snapshot();
    assert!(snap1.is_live(r0));
    assert!(snap1.is_live(r1));
    assert_eq!(storage.resolve_doc_ids(&[r0, r1]).unwrap(), vec![Some(100), Some(200)]);

    let mut tx = TxContext::new(&storage, &mut cache, &mut leaf_parent, manifest, ann);
    tx.tombstone_row(r0).unwrap();
    let mut seg0 = tx.get_seg_meta(0).unwrap();
    seg0.row_count = 3;
    tx.put_seg_meta(0, seg0);
    tx.put_id_map(100, r2);
    tx.set_row_doc_id(r2, 100).unwrap();
    tx.put_vector(r2, vec![9.0, 9.1, 9.2, 9.3]);

    let flat = tx.get_vectors_flat(&[r1, r2]).unwrap();
    assert_eq!(flat, vec![2.0, 2.1, 2.2, 2.3, 9.0, 9.1, 9.2, 9.3]);

    // Snap1 still sees r0 live before commit, and even after commit!
    tx.commit().unwrap();
    assert!(snap1.is_live(r0));

    let snap2 = storage.segment_snapshot();
    assert!(!snap2.is_live(r0));
    assert!(snap2.is_live(r1));
    assert!(snap2.is_live(r2));
    assert_eq!(storage.get_id_map(100).unwrap(), Some(r2));
}

#[test]
fn test_tx_visit_overlays_row_patch_on_dirty_rows_and_columns() {
    use izzydb_core::schema::{AttributeType, AttributeValue};

    use crate::codec::RowView;

    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::new(TreeConfig::new(4, DistanceMetric::L2Squared));
    let (storage, manifest, ann) = Storage::open(dir.path(), &cfg).unwrap();
    let mut cache = HashMap::new();
    let mut leaf_parent = HashMap::new();

    let r0 = RowId::new(0, 0);
    let r1 = RowId::new(0, 5);

    let base_row = |v: i64| {
        let patch = crate::codec::encode_row_patch(&[
            (1, AttributeValue::Int(v)),
            (2, AttributeValue::String("base".into())),
        ])
        .unwrap();
        crate::codec::apply_row_patch(None, &patch).unwrap()
    };

    let (manifest, ann) = {
        let mut tx = TxContext::new(&storage, &mut cache, &mut leaf_parent, manifest, ann);
        tx.put_row_bytes(r0, base_row(1));
        tx.commit().unwrap()
    };

    // A staged row patch must overlay a staged put (not only committed bytes),
    // both for rows already in the DB and for rows beyond the DB scan (tx tail).
    let mut tx = TxContext::new(&storage, &mut cache, &mut leaf_parent, manifest, ann);
    tx.put_row_bytes(r0, base_row(10));
    tx.stage_row_patch(r0, 1, AttributeValue::Int(99));
    tx.put_row_bytes(r1, base_row(20));
    tx.stage_row_patch(r1, 1, AttributeValue::Int(77));

    let single = RowView::parse(&tx.get_row_bytes(r0).unwrap().unwrap())
        .unwrap()
        .decode_field(1)
        .unwrap();
    assert_eq!(single, Some(AttributeValue::Int(99)));

    let mut seen: Vec<(RowId, AttributeValue)> = Vec::new();
    tx.visit_segment_live_rows_in_tx(0, |row, bytes| {
        let value = RowView::parse(bytes)?.decode_field(1)?.unwrap();
        seen.push((row, value));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        seen,
        vec![
            (r0, AttributeValue::Int(99)),
            (r1, AttributeValue::Int(77)),
        ]
    );

    // Same overlay rule for column blocks: staged patch wins over staged put.
    let ten = AttributeValue::Int(10);
    let mut builder = crate::column::ColumnBlockBuilder::new(AttributeType::Int);
    builder.set_attr_value(3, &ten).unwrap();
    tx.put_column_block(0, 7, 0, builder.encode());
    tx.stage_column_patch(0, 7, 0, AttributeType::Int, 3, AttributeValue::Int(42));
    let block = tx.get_column_block_bytes(0, 7, 0).unwrap().unwrap();
    let view = crate::column::ColumnBlockView::parse(&block).unwrap();
    assert_eq!(view.decode_attr_value(3).unwrap(), AttributeValue::Int(42));
}
