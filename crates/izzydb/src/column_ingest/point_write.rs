use std::collections::{BTreeMap, BTreeSet};

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeValue, Attributes, SchemaEntry};
use izzydb_storage::bsi::{
    BSI_BASE_PLANE, BSI_CHUNK_ROWS, BSI_MAX_VALUE_PLANES, BSI_PRESENT_PLANE, BsiChunkBuilder,
    ordered_value,
};
use izzydb_storage::codec::{
    RowView, SEG_FLAG_HAS_COLUMNS, TAG_PRESENT, column_key, encode_row_patch,
    extract_index_keys_for_attr, make_posting_key, merge_row_patches,
};
use izzydb_storage::column::encode_column_block_patch;
use izzydb_storage::node::LeafNodeView;
use izzydb_storage::{LeafVisitAction, TxContext};

use crate::Collection;

pub(super) type Changes = BTreeMap<RowId, BTreeMap<AttrId, AttributeValue>>;

pub(super) fn writable_field<'a>(
    collection: &'a Collection,
    name: &str,
) -> Result<&'a SchemaEntry> {
    let entry = collection
        .schema
        .get_by_name(name)
        .ok_or_else(|| TreeError::InvalidSchema(format!("unknown column '{name}'")))?;
    if entry.full_text_search.is_some() {
        return Err(TreeError::InvalidSchema(format!(
            "column '{name}' uses full-text search"
        )));
    }

    Ok(entry)
}

impl Collection {
    /// Update non-FTS fields of a live document without allocating a new row.
    pub fn set_columns(&mut self, id: DocId, attrs: Attributes) -> Result<()> {
        self.set_columns_batch(&[(id, attrs)])
    }

    /// Atomically update non-FTS fields in place. Later updates to a field win.
    pub fn set_columns_batch(&mut self, updates: &[(DocId, Attributes)]) -> Result<()> {
        let ids: Vec<_> = updates.iter().map(|(id, _)| *id).collect();
        for (_, attrs) in updates {
            for name in attrs.keys() {
                writable_field(self, name)?;
            }
            self.schema.validate_attributes(attrs)?;
        }
        let mut changes = Changes::new();
        for ((id, attrs), row) in updates.iter().zip(self.storage.multi_get_id_map(&ids)?) {
            let row = row.ok_or(TreeError::DocumentNotFound(*id))?;
            changes.entry(row).or_default().extend(
                attrs.iter().map(|(name, value)| {
                    (self.schema.get_by_name(name).unwrap().id, value.clone())
                }),
            );
        }
        apply_changes(self, changes)?;
        Ok(())
    }
}

pub(super) fn apply_changes(collection: &mut Collection, changes: Changes) -> Result<usize> {
    let schema = &collection.schema;
    let storage = &collection.storage;
    let snapshot = collection.segment_snapshot();
    let mut tx = TxContext::new(
        storage,
        &mut collection.internal_cache,
        &mut collection.leaf_parent,
        collection.manifest.clone(),
        collection.ann_meta.clone(),
    );
    let mut blocks = BTreeMap::<_, BTreeMap<_, _>>::new();
    let mut bsi = BTreeMap::<SegmentId, BTreeSet<(u32, AttrId)>>::new();
    let mut affected_leaves = BTreeSet::new();
    let mut invalidate = BTreeSet::new();
    let mut updated = 0;

    for (row, mut fields) in changes {
        let bytes = storage
            .get_row_bytes_pinned(row)?
            .ok_or_else(|| TreeError::CorruptedData(format!("cf_rows missing live row {row:?}")))?;
        let view = RowView::parse(&bytes)?;
        let sealed = snapshot
            .get(row.seg())
            .is_some_and(|entry| entry.meta.flags & SEG_FLAG_HAS_COLUMNS != 0);
        let mut unchanged = Vec::new();
        for (&id, value) in &fields {
            let previous = view.decode_field(id)?.unwrap_or(AttributeValue::Null);
            let unchanged_value = match (&previous, value) {
                (AttributeValue::Float(old), AttributeValue::Float(new)) => {
                    old.to_bits() == new.to_bits()
                }
                _ => previous == *value,
            };
            if unchanged_value {
                unchanged.push(id);
                continue;
            }
            let entry = schema.get_by_id(id).unwrap();
            if sealed && entry.is_columnar() {
                blocks
                    .entry((row.seg(), id, row.block_idx()))
                    .or_default()
                    .insert(row.slot(), value.clone());
            }
            if !entry.filterable {
                continue;
            }
            invalidate.insert(id);
            change_postings(&mut tx, row, entry, &previous, value)?;
            if collection.ann_meta.is_some()
                && izzydb_storage::LeafAttrSpec::is_supported(entry.attr_type)
            {
                affected_leaves.insert(row);
            }
            if sealed
                && matches!(
                    entry.attr_type,
                    izzydb_core::schema::AttributeType::Int
                        | izzydb_core::schema::AttributeType::Uint
                        | izzydb_core::schema::AttributeType::Float
                )
            {
                bsi.entry(row.seg())
                    .or_default()
                    .insert((row.local() / BSI_CHUNK_ROWS, id));
            }
        }
        for id in unchanged {
            fields.remove(&id);
        }
        if !fields.is_empty() {
            let patch = encode_row_patch(&fields, schema)?;
            let materialized =
                merge_row_patches(Some(&bytes), [patch.as_slice()]).ok_or_else(|| {
                    TreeError::CorruptedData(format!("cf_rows cannot merge row {row:?}"))
                })?;
            tx.merge_row(row, patch, materialized);
            updated += 1;
        }
    }

    if updated == 0 {
        return Ok(0);
    }
    for ((seg, id, block), slots) in blocks {
        let kind = schema.get_by_id(id).unwrap().attr_type;
        tx.merge_column_block(
            column_key(seg, id, block),
            encode_column_block_patch(kind, false, &slots)?,
        );
    }
    for (seg, chunks) in bsi {
        rebuild_bsi(&mut tx, seg, chunks, collection.config.bit_sliced_index)?;
    }
    if !affected_leaves.is_empty() {
        storage.visit_leaf_nodes_from(0, |id, bytes| {
            let leaf = LeafNodeView::parse(
                bytes,
                storage.dim(),
                storage.padded_dim(),
                storage.rabitq_words(),
            )?;
            if (0..leaf.slot_cap).any(|slot| {
                leaf.is_live(slot)
                    && snapshot
                        .resolve_row(leaf.row_id(slot))
                        .is_some_and(|row| affected_leaves.contains(&row))
            }) {
                let node = tx.get_leaf_node(id)?;
                tx.put_leaf_node(id, node);
            }
            Ok(LeafVisitAction::Continue)
        })?;
    }
    let (manifest, ann) = tx.commit()?;
    for id in invalidate {
        storage.invalidate_attr_postings(id);
    }
    collection.apply_tx_commit(manifest, ann);
    Ok(updated)
}

fn change_postings(
    tx: &mut TxContext<'_>,
    row: RowId,
    entry: &SchemaEntry,
    previous: &AttributeValue,
    value: &AttributeValue,
) -> Result<()> {
    let before: BTreeSet<_> = extract_index_keys_for_attr(entry.id, previous)?
        .into_iter()
        .collect();
    let after: BTreeSet<_> = extract_index_keys_for_attr(entry.id, value)?
        .into_iter()
        .collect();
    for key in before.difference(&after) {
        tx.merge_attr_posting(make_posting_key(key, row.seg()), row.local(), false);
        tx.adjust_attr_count(key, -1);
    }
    for key in after.difference(&before) {
        tx.merge_attr_posting(make_posting_key(key, row.seg()), row.local(), true);
        tx.adjust_attr_count(key, 1);
        if entry.attr_type.is_ordered() && key[2] != TAG_PRESENT {
            tx.widen_zone(row.seg(), entry.id, key[2], &key[3..])?;
        }
    }
    Ok(())
}

fn rebuild_bsi(
    tx: &mut TxContext<'_>,
    seg: SegmentId,
    chunks: BTreeSet<(u32, AttrId)>,
    build_missing: bool,
) -> Result<()> {
    let mut builders = BTreeMap::new();
    for (chunk, id) in chunks {
        if build_missing
            || tx
                .storage()
                .get_bsi_plane(seg, id, chunk, BSI_BASE_PLANE)?
                .is_some()
        {
            builders.insert((chunk, id), BsiChunkBuilder::new());
        }
    }
    if builders.is_empty() {
        return Ok(());
    }
    tx.visit_segment_live_rows_in_tx(seg, |row, bytes| {
        let chunk = row.local() / BSI_CHUNK_ROWS;
        let view = RowView::parse(bytes)?;
        for (&(_, id), builder) in builders.range_mut((chunk, AttrId::MIN)..=(chunk, AttrId::MAX)) {
            if let Some(value) = ordered_value(&view.get_scalar(id)?) {
                builder.insert(row.local() % BSI_CHUNK_ROWS, value);
            }
        }
        Ok(())
    })?;
    for ((chunk, id), builder) in builders {
        for plane in (0..BSI_MAX_VALUE_PLANES).chain([BSI_BASE_PLANE, BSI_PRESENT_PLANE]) {
            tx.delete_bsi_plane(seg, id, chunk, plane);
        }
        for (plane, bytes) in builder.encode_planes() {
            tx.put_bsi_plane_bytes(seg, id, chunk, plane, bytes);
        }
    }
    Ok(())
}
