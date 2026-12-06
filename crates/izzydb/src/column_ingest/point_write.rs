//! Shared change engine behind [`Collection::set_columns`] and [`Collection::publish_columns`].
//!
//! Every column write — a single point update or a whole-column publish — reduces to a set of
//! cell changes `(RowId, AttrId) -> AttributeValue` (`Null` clears). [`apply_cell_changes_in_tx`]
//! stages the merge operands and derived-index deltas for those cells inside one [`TxContext`],
//! so the whole change commits atomically through the normal commit pipeline:
//!
//! - `cf_rows`: one `RowPatch` operand per touched row,
//! - `cf_columns`: `ColumnBlockPatch` operands for sealed segments that carry column blocks,
//! - `cf_attr_postings`: `SegPostingPatch` operands (`-old key`, `+new key`) for filterable attrs,
//! - `default[0x06]` counts and `default[0x12]` zones (zones only ever widen),
//! - `cf_bsi`: affected chunks rebuilt for sealed segments that carry a bit-sliced index,
//! - `cf_leaf_entries` / `cf_node_summaries`: affected leaves marked dirty so the commit pipeline
//!   recomputes their colocated attribute blocks and ancestor summaries.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeValue, Attributes, CollectionSchema, SchemaEntry};
use izzydb_storage::bsi::{
    BSI_BASE_PLANE, BSI_CHUNK_ROWS, BSI_PRESENT_PLANE, BsiChunkBuilder, decode_base, ordered_value,
};
use izzydb_storage::codec::{
    RowPatchBuilder, RowView, SEG_FLAG_HAS_COLUMNS, SegPostingPatch, SegmentState, TAG_FLOAT,
    TAG_INT, TAG_STRING, TAG_UINT, decode_row_entries, extract_index_keys_for_attr,
    make_posting_key,
};
use izzydb_storage::column::{ColumnBlockPatch, ColumnPatchMode};
use izzydb_storage::node::LeafNodeView;
use izzydb_storage::{LeafAttrSpec, LeafVisitAction, TxContext};

use crate::collection::Collection;

/// Cell changes keyed by row: `row -> [(attr_id, new value)]`, `Null` meaning "clear".
///
/// ```text
/// { RowId(3, 17) => [(attr 4, Float(0.5)), (attr 9, Null)] }
/// ```
pub(crate) type CellChanges = BTreeMap<RowId, Vec<(AttrId, AttributeValue)>>;

/// Knobs for [`apply_cell_changes_in_tx`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ApplyOptions {
    /// Collection builds `cf_bsi` at seal time (`CollectionConfig::bit_sliced_index`).
    pub bsi_enabled: bool,
    /// Build a missing BSI for sealed segments (whole-column ingest) instead of only refreshing
    /// BSIs that already exist (point writes).
    pub build_missing_bsi: bool,
}

/// What [`apply_cell_changes_in_tx`] changed.
///
/// Reported back to `publish_columns` so [`ColumnPublishStats`](super::ColumnPublishStats) can
/// tell callers how much of the input actually modified stored data.
///
/// ```text
/// ApplyStats { cells_changed: 640, rows_changed: 600, leaves_marked: 12 }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ApplyStats {
    /// Cells whose stored value actually changed.
    pub cells_changed: u64,
    /// Rows with at least one changed cell.
    pub rows_changed: u64,
    /// Leaves whose colocated attribute blocks were marked for recomputation.
    pub leaves_marked: u64,
}

/// Compare two values bit-exactly (so `-0.0 != 0.0` and `NaN == NaN` payload-wise).
#[inline]
fn values_exact_eq(a: &AttributeValue, b: &AttributeValue) -> bool {
    match (a, b) {
        (AttributeValue::Float(x), AttributeValue::Float(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

/// Reject columns that cannot be written through the column-ingest paths.
pub(crate) fn validate_ingest_entry(entry: &SchemaEntry) -> Result<()> {
    if entry.full_text_search.is_some() {
        return Err(TreeError::InvalidAttribute {
            name: entry.name.clone(),
            reason: "full-text attributes cannot be written through column ingest or \
                     set_columns; use upsert/patch so the FTS index stays in sync"
                .into(),
        });
    }
    Ok(())
}

/// Validate one value against the schema entry's declared type.
pub(crate) fn validate_attr_value(
    schema: &CollectionSchema,
    entry: &SchemaEntry,
    val: &AttributeValue,
) -> Result<()> {
    let mut single = Attributes::new();
    single.insert(entry.name.clone(), val.clone());
    schema.validate_attributes(&single)
}

/// Stage `changes` into `tx`. Cells equal to their current value are skipped.
pub(crate) fn apply_cell_changes_in_tx(
    tx: &mut TxContext<'_>,
    schema: &CollectionSchema,
    changes: &CellChanges,
    opts: ApplyOptions,
) -> Result<ApplyStats> {
    let mut stats = ApplyStats::default();
    // (seg, attr) -> affected BSI chunks
    let mut bsi_chunks: BTreeMap<(SegmentId, AttrId), BTreeSet<u32>> = BTreeMap::new();
    let mut touched_rows: Vec<RowId> = Vec::new();
    let mut leaf_attr_touched = false;
    let leaf_specs: Vec<LeafAttrSpec> = tx.storage().leaf_attr_specs();
    let mut col_patches: BTreeMap<(SegmentId, AttrId, u32), ColumnBlockPatch> = BTreeMap::new();
    let mut seg_meta_cache: BTreeMap<SegmentId, Option<(SegmentState, u8, u32)>> = BTreeMap::new();

    for (&row, targets) in changes {
        let Some(old_bytes) = tx.get_row_bytes(row)? else {
            continue;
        };
        let old_entries = decode_row_entries(&old_bytes)?;
        let seg = row.seg();
        let seg_info = *seg_meta_cache
            .entry(seg)
            .or_insert_with(|| tx.get_seg_meta(seg).map(|m| (m.state, m.flags, m.row_count)));
        let mut patch = RowPatchBuilder::new();
        let mut row_changed = false;

        for (attr_id, new_val) in targets {
            let Some(entry) = schema.get_by_id(*attr_id) else {
                return Err(TreeError::InvalidSchema(format!(
                    "column ingest targets unknown attribute id {attr_id}"
                )));
            };
            let old_val = old_entries
                .iter()
                .find(|(id, _)| id == attr_id)
                .map(|(_, v)| v.clone())
                .unwrap_or(AttributeValue::Null);
            if values_exact_eq(&old_val, new_val) {
                continue;
            }
            row_changed = true;
            stats.cells_changed += 1;
            patch.set(entry.id, &entry.name, new_val)?;

            if entry.filterable {
                stage_index_delta(tx, entry, row, &old_val, new_val)?;
                if let Some((_, _, _)) = seg_info
                    && entry.attr_type.is_ordered()
                    && matches!(
                        entry.attr_type,
                        izzydb_core::schema::AttributeType::Int
                            | izzydb_core::schema::AttributeType::Uint
                            | izzydb_core::schema::AttributeType::Float
                    )
                {
                    bsi_chunks
                        .entry((seg, entry.id))
                        .or_default()
                        .insert(row.local() / BSI_CHUNK_ROWS);
                }
            }

            if entry.is_columnar()
                && let Some((SegmentState::Sealed, flags, _)) = seg_info
                && (flags & SEG_FLAG_HAS_COLUMNS) != 0
            {
                col_patches
                    .entry((seg, entry.id, row.block_idx()))
                    .or_insert_with(|| ColumnBlockPatch::new(ColumnPatchMode::Patch, entry.attr_type))
                    .set(row.slot(), new_val.clone());
            }

            if leaf_specs.iter().any(|s| s.attr_id == entry.id) {
                leaf_attr_touched = true;
            }
        }

        if row_changed {
            stats.rows_changed += 1;
            tx.merge_row_patch(row, patch.encode())?;
            touched_rows.push(row);
        }
    }

    for ((seg, attr, block), patch) in col_patches {
        tx.merge_column_patch(seg, attr, block, patch)?;
    }

    // Bit-sliced index refresh (after row patches so overlay reads see the new values).
    if opts.bsi_enabled {
        let touched: HashSet<RowId> = touched_rows.iter().copied().collect();
        for ((seg, attr), chunks) in bsi_chunks {
            let Some(entry) = schema.get_by_id(attr) else {
                continue;
            };
            let Some(meta) = tx.get_seg_meta(seg) else {
                continue;
            };
            if meta.state != SegmentState::Sealed || (meta.flags & SEG_FLAG_HAS_COLUMNS) == 0 {
                continue;
            }
            let has_bsi = tx.storage().get_bsi_plane(seg, attr, 0, BSI_BASE_PLANE)?.is_some();
            let rebuild: Vec<u32> = if has_bsi {
                chunks.into_iter().collect()
            } else if opts.build_missing_bsi {
                (0..meta.row_count.div_ceil(BSI_CHUNK_ROWS)).collect()
            } else {
                continue;
            };
            for chunk in rebuild {
                rebuild_bsi_chunk(tx, entry, seg, chunk, meta.row_count, &touched)?;
            }
        }
    }

    // Leaf-colocated attribute blocks + node summaries.
    if leaf_attr_touched && tx.ann_meta().is_some() {
        let touched: HashSet<RowId> = touched_rows.iter().copied().collect();
        stats.leaves_marked = mark_leaves_dirty(tx, &touched)?;
    }
    Ok(stats)
}

/// Stage `-old keys` / `+new keys` postings, counts, and zones for one filterable cell.
fn stage_index_delta(
    tx: &mut TxContext<'_>,
    entry: &SchemaEntry,
    row: RowId,
    old_val: &AttributeValue,
    new_val: &AttributeValue,
) -> Result<()> {
    let old_keys = if matches!(old_val, AttributeValue::Null) {
        Vec::new()
    } else {
        extract_index_keys_for_attr(entry.id, old_val)?
    };
    let new_keys = if matches!(new_val, AttributeValue::Null) {
        Vec::new()
    } else {
        extract_index_keys_for_attr(entry.id, new_val)?
    };
    let seg = row.seg();
    let local = row.local();
    for key in old_keys.iter().filter(|k| !new_keys.contains(k)) {
        tx.merge_posting_patch(
            make_posting_key(key, seg),
            SegPostingPatch::new([], [local]),
        );
        tx.adjust_attr_count(key, -1);
    }
    for key in new_keys.iter().filter(|k| !old_keys.contains(k)) {
        let tag = key[2];
        tx.merge_posting_patch(
            make_posting_key(key, seg),
            SegPostingPatch::new([local], []),
        );
        tx.adjust_attr_count(key, 1);
        if key.len() > 3
            && matches!(tag, TAG_INT | TAG_UINT | TAG_FLOAT | TAG_STRING)
            && entry.attr_type.is_ordered()
        {
            tx.widen_zone(seg, entry.id, tag, &key[3..])?;
        }
    }
    Ok(())
}

/// Recompute and stage every BSI plane of `(seg, attr, chunk)` from the rows currently visible
/// to `tx` (committed values with this transaction's row patches applied).
fn rebuild_bsi_chunk(
    tx: &mut TxContext<'_>,
    entry: &SchemaEntry,
    seg: SegmentId,
    chunk: u32,
    row_count: u32,
    touched: &HashSet<RowId>,
) -> Result<()> {
    let first = chunk * BSI_CHUNK_ROWS;
    let last = row_count.min(first.saturating_add(BSI_CHUNK_ROWS));
    let rows: Vec<RowId> = (first..last).map(|l| RowId::new(seg, l)).collect();
    let mut builder = BsiChunkBuilder::new();
    for batch in rows.chunks(4096) {
        let fetched: Vec<Option<Vec<u8>>> = {
            let slices = tx.storage().multi_get_row_bytes_pinned(batch)?;
            slices.iter().map(|s| s.as_ref().map(|b| b.to_vec())).collect()
        };
        for (&row, committed) in batch.iter().zip(fetched) {
            if tx.resolve_row(row) != Some(row) {
                continue;
            }
            let bytes = if touched.contains(&row) {
                tx.get_row_bytes(row)?
            } else {
                committed
            };
            let Some(bytes) = bytes else { continue };
            let view = RowView::parse(&bytes)?;
            let scalar = view.get_scalar(entry.id)?;
            if let Some(ordered) = ordered_value(&scalar) {
                builder.insert(row.local() % BSI_CHUNK_ROWS, ordered);
            }
        }
    }
    let planes = builder.encode_planes();
    let old_width = tx
        .storage()
        .get_bsi_plane(seg, entry.id, chunk, BSI_BASE_PLANE)?
        .and_then(|b| decode_base(&b))
        .map_or(0, |(_, w)| w);
    let new_planes: HashSet<u8> = planes.iter().map(|(p, _)| *p).collect();
    for plane in 0..old_width {
        if !new_planes.contains(&plane) {
            tx.delete_bsi_plane_bytes(seg, entry.id, chunk, plane);
        }
    }
    for (plane, bytes) in planes {
        debug_assert!(plane == BSI_BASE_PLANE || plane == BSI_PRESENT_PLANE || plane < 64);
        tx.put_bsi_plane_bytes(seg, entry.id, chunk, plane, bytes);
    }
    Ok(())
}

/// Mark every leaf holding one of `rows` dirty. Returns the number of leaves marked.
fn mark_leaves_dirty(tx: &mut TxContext<'_>, rows: &HashSet<RowId>) -> Result<u64> {
    if rows.is_empty() {
        return Ok(0);
    }
    let storage = tx.storage();
    let (dim, padded_dim, rabitq_words) = storage.leaf_view_params();
    let mut hit: Vec<u32> = Vec::new();
    storage.visit_leaf_nodes_from(0, |leaf_id, bytes| {
        let view = LeafNodeView::parse(bytes, dim, padded_dim, rabitq_words)?;
        for slot in 0..view.slot_cap {
            if !view.is_live(slot) {
                continue;
            }
            let row = view.row_id(slot);
            let resolved = tx.resolve_row(row).unwrap_or(row);
            if rows.contains(&resolved) {
                hit.push(leaf_id);
                break;
            }
        }
        Ok(LeafVisitAction::Continue)
    })?;
    let n = hit.len() as u64;
    for leaf_id in hit {
        tx.mark_leaf_attrs_dirty(leaf_id)?;
    }
    Ok(n)
}

impl Collection {
    /// Overwrite attributes on one live document in place, keeping its `RowId`.
    ///
    /// Unlike [`Collection::patch`], this never copies the row: it stages RocksDB merge operands
    /// against `cf_rows`, `cf_columns` and `cf_attr_postings` and updates counts, zones, the
    /// bit-sliced index and leaf summaries incrementally. Use `Null` to clear a column. Full-text
    /// attributes are rejected; vectors are untouched.
    ///
    /// ```text
    /// col.set_columns(7, attrs([("score", Float(0.9)), ("tag", Null)]))?;
    /// ```
    pub fn set_columns(&mut self, id: DocId, attrs: Attributes) -> Result<()> {
        self.set_columns_batch(&[(id, attrs)])
    }

    /// Atomically overwrite attributes on many live documents in place (see
    /// [`Collection::set_columns`]). Fails with [`TreeError::DocumentNotFound`] — changing
    /// nothing — if any document does not exist. Repeated `DocId`s apply in order.
    pub fn set_columns_batch(&mut self, updates: &[(DocId, Attributes)]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        for (_, attrs) in updates {
            self.schema.validate_attributes(attrs)?;
            for name in attrs.keys() {
                let entry = self.schema.get_by_name(name).ok_or_else(|| {
                    TreeError::InvalidAttribute {
                        name: name.clone(),
                        reason: "attribute is not declared in collection schema".into(),
                    }
                })?;
                validate_ingest_entry(entry)?;
            }
        }
        let ids: Vec<DocId> = updates.iter().map(|(id, _)| *id).collect();
        let rows = self.storage.multi_get_id_map(&ids)?;
        let mut changes: CellChanges = BTreeMap::new();
        for ((id, attrs), row) in updates.iter().zip(rows) {
            let row = row.ok_or(TreeError::DocumentNotFound(*id))?;
            let cells = changes.entry(row).or_default();
            for (name, val) in attrs {
                let attr_id = self.schema.get_by_name(name).expect("validated").id;
                match cells.iter_mut().find(|(a, _)| *a == attr_id) {
                    Some(slot) => slot.1 = val.clone(),
                    None => cells.push((attr_id, val.clone())),
                }
            }
        }
        let opts = ApplyOptions {
            bsi_enabled: self.segments.bit_sliced_index,
            build_missing_bsi: false,
        };
        let mut tx = izzydb_storage::TxContext::new(
            &self.storage,
            &mut self.internal_cache,
            &mut self.leaf_parent,
            self.manifest.clone(),
            self.ann_meta.clone(),
        );
        let stats = apply_cell_changes_in_tx(&mut tx, &self.schema, &changes, opts)?;
        if stats.cells_changed > 0 {
            let (manifest, ann_meta) = tx.commit()?;
            self.apply_tx_commit(manifest, ann_meta);
        }
        Ok(())
    }
}
