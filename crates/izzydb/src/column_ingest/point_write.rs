//! In-place cell changes: the shared engine behind `set_columns` and `publish_columns`.

use std::collections::{BTreeSet, HashSet};

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{
    AttributeType, AttributeValue, Attributes, CollectionSchema, SchemaEntry,
};
use izzydb_storage::codec::{
    RawScalar, RowFieldRef, RowView, SEG_FLAG_HAS_COLUMNS, SegmentState,
    extract_index_keys_for_attr, make_posting_key, ordered_type_tag,
};
use izzydb_storage::column::{ColumnBlockBuilder, ColumnDict};
use izzydb_storage::leaf_attrs::LeafAttrSpec;
use izzydb_storage::node::LeafNodeView;
use izzydb_storage::{DictCodeOutcome, LeafVisitAction, TxContext};

use crate::bsi::bsi_specs;
use crate::collection::Collection;

/// Validate one attribute value against its schema entry.
#[inline]
pub(crate) fn validate_attr_value(
    schema: &CollectionSchema,
    entry: &SchemaEntry,
    val: &AttributeValue,
) -> Result<()> {
    let mut single = Attributes::new();
    single.insert(entry.name.clone(), val.clone());
    schema.validate_attributes(&single)
}

/// Exact equality for attribute values (floats compared by bits).
#[inline]
pub(crate) fn attr_values_exact_eq(a: &AttributeValue, b: &AttributeValue) -> bool {
    match (a, b) {
        (AttributeValue::Float(x), AttributeValue::Float(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

/// Whether `seg` serves columnar attributes from `cf_columns` inside `tx`.
fn seg_serves_columns(tx: &TxContext<'_>, seg: SegmentId) -> bool {
    tx.get_seg_meta(seg).is_some_and(|m| {
        m.state == SegmentState::Sealed && (m.flags & SEG_FLAG_HAS_COLUMNS) != 0
    })
}

/// Read the current value of `entry` at `row`, honoring staged patches in `tx`.
fn read_old_value(
    tx: &TxContext<'_>,
    entry: &SchemaEntry,
    row: RowId,
    from_columns: bool,
) -> Result<AttributeValue> {
    if from_columns && entry.is_columnar() {
        let bytes = tx.get_column_block_bytes(row.seg(), entry.id, row.block_idx())?;
        return match bytes {
            Some(bytes) => {
                let view = izzydb_storage::ColumnBlockView::parse(&bytes)?;
                if !view.is_present(row.slot()) {
                    Ok(AttributeValue::Null)
                } else if view.is_dict() {
                    let code = view.get_dict_code(row.slot()).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "dictionary-encoded ColumnBlock present slot missing code".into(),
                        )
                    })?;
                    let chunk = row.block_idx() >> 8;
                    let raw = tx.column_dict_entry(row.seg(), entry.id, chunk, code)?;
                    let text = String::from_utf8(raw).map_err(|e| {
                        TreeError::CorruptedData(format!("column dictionary utf8: {e}"))
                    })?;
                    Ok(AttributeValue::String(text))
                } else if view.is_fsst() {
                    let chunk = row.block_idx() >> 8;
                    let table = tx
                        .column_fsst_table(row.seg(), entry.id, chunk)?
                        .ok_or_else(|| {
                            TreeError::CorruptedData(format!(
                                "missing chunk FSST table for FSST-encoded block at seg {} attr {} chunk {chunk}",
                                row.seg(),
                                entry.id
                            ))
                        })?;
                    let comp = view.fsst_bytes_at(row.slot()).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "FSST-encoded ColumnBlock present slot missing bytes".into(),
                        )
                    })?;
                    Ok(AttributeValue::String(table.decompress_string(comp)?))
                } else {
                    view.decode_attr_value(row.slot())
                }
            }
            None => Ok(AttributeValue::Null),
        };
    }
    let bytes = tx.get_row_bytes(row)?;
    match bytes {
        Some(bytes) => {
            let view = RowView::parse(&bytes)?;
            Ok(view.decode_field(entry.id)?.unwrap_or(AttributeValue::Null))
        }
        None => Ok(AttributeValue::Null),
    }
}

/// Stage one FSST-enabled `String` column cell update against the chunk's immutable
/// symbol table. Unseen strings compress through escape codes, so the table is never
/// modified and no cache invalidation is needed. Falls back to a raw patch when the
/// effective block is not FSST-coded and the chunk has no FSST table (raw fallback).
fn stage_fsst_column_change(
    tx: &mut TxContext<'_>,
    entry: &SchemaEntry,
    row: RowId,
    new_val: &AttributeValue,
    _ctx: &mut CellChangeCtx,
) -> Result<()> {
    let seg = row.seg();
    let attr_id = entry.id;
    let block = row.block_idx();
    let slot = row.slot();
    let chunk = block >> 8;
    let effective_bytes = tx.get_column_block_bytes(seg, attr_id, block)?;
    let effective_view = match &effective_bytes {
        Some(bytes) => Some(izzydb_storage::ColumnBlockView::parse(bytes)?),
        None => None,
    };
    let fsst_path = match &effective_view {
        Some(view) => view.is_fsst(),
        None => tx.column_fsst_exists(seg, attr_id, chunk)?,
    };
    if !fsst_path {
        tx.stage_column_patch(seg, attr_id, block, entry.attr_type, slot, new_val.clone());
        return Ok(());
    }
    let table = tx.column_fsst_table(seg, attr_id, chunk)?.ok_or_else(|| {
        TreeError::CorruptedData(format!(
            "missing chunk FSST table for seg {seg} attr {attr_id} chunk {chunk}"
        ))
    })?;
    match new_val {
        AttributeValue::Null => {
            tx.stage_column_fsst_patch(seg, attr_id, block, entry.attr_type, slot, None);
            Ok(())
        }
        AttributeValue::String(s) => {
            tx.stage_column_fsst_patch(
                seg,
                attr_id,
                block,
                entry.attr_type,
                slot,
                Some(table.compress(s.as_bytes())),
            );
            Ok(())
        }
        _ => Err(TreeError::InvalidAttribute {
            name: entry.name.clone(),
            reason: "FSST-encoded String column received a non-string value".into(),
        }),
    }
}

/// Stage one dictionary-enabled `String` column cell update, appending unseen strings to the
/// chunk dictionary or materializing this block to raw when dictionary limits overflow.
fn stage_dictionary_column_change(
    tx: &mut TxContext<'_>,
    entry: &SchemaEntry,
    row: RowId,
    new_val: &AttributeValue,
    ctx: &mut CellChangeCtx,
) -> Result<()> {
    let seg = row.seg();
    let attr_id = entry.id;
    let block = row.block_idx();
    let slot = row.slot();
    let chunk = block >> 8;
    let effective_bytes = tx.get_column_block_bytes(seg, attr_id, block)?;
    let effective_view = match &effective_bytes {
        Some(bytes) => Some(izzydb_storage::ColumnBlockView::parse(bytes)?),
        None => None,
    };
    // An FSST block in a dictionary+FSST chunk is updated through its immutable
    // FSST table, never through the dictionary or raw encodings. Writing to an
    // all-null block (`effective_view` is `None`) of a chunk that fell back to
    // FSST likewise stages an FSST patch, keeping the chunk uniformly FSST-coded
    // instead of creating a mixed raw block.
    if effective_view.as_ref().is_some_and(|v| v.is_fsst())
        || (effective_view.is_none()
            && entry.fsst
            && tx.column_fsst_exists(seg, attr_id, chunk)?)
    {
        return stage_fsst_column_change(tx, entry, row, new_val, ctx);
    }
    let dict_path = match &effective_view {
        Some(view) => view.is_dict(),
        None => {
            tx.column_dict_exists(seg, attr_id, chunk)?
                || (matches!(new_val, AttributeValue::String(_))
                    && !tx.column_chunk_has_blocks(seg, attr_id, chunk)?)
        }
    };
    if !dict_path {
        tx.stage_column_patch(seg, attr_id, block, entry.attr_type, slot, new_val.clone());
        return Ok(());
    }
    ctx.touched_dict_chunks.insert((seg, attr_id, chunk));
    match new_val {
        AttributeValue::Null => {
            tx.stage_column_dict_code_patch(seg, attr_id, block, entry.attr_type, slot, None);
            Ok(())
        }
        AttributeValue::String(s) => {
            match tx.lookup_or_append_column_dict_code(seg, attr_id, chunk, s)? {
                DictCodeOutcome::Found(code) | DictCodeOutcome::Appended(code) => {
                    tx.stage_column_dict_code_patch(
                        seg,
                        attr_id,
                        block,
                        entry.attr_type,
                        slot,
                        Some(code),
                    );
                    Ok(())
                }
                DictCodeOutcome::Overflow => {
                    materialize_dict_block_raw(
                        tx,
                        entry,
                        row,
                        new_val,
                        effective_bytes.as_deref(),
                    )
                }
                DictCodeOutcome::Missing => {
                    // No blocks existed in this chunk and no dictionary existed yet (e.g., an
                    // all-null chunk): create a fresh dictionary for this block's first value.
                    let mut dict = ColumnDict::new();
                    let code = dict.append(s.as_bytes())?;
                    tx.put_column_dict(seg, attr_id, chunk, dict);
                    tx.stage_column_dict_code_patch(
                        seg,
                        attr_id,
                        block,
                        entry.attr_type,
                        slot,
                        Some(code),
                    );
                    Ok(())
                }
            }
        }
        _ => Err(TreeError::InvalidAttribute {
            name: entry.name.clone(),
            reason: "dictionary-encoded String column received a non-string value".into(),
        }),
    }
}

/// Decode an effective dictionary-coded block into a raw `String` block, apply `new_val` at
/// `row.slot()`, and stage the raw block put (replacing any earlier dictionary-code patches).
fn materialize_dict_block_raw(
    tx: &mut TxContext<'_>,
    entry: &SchemaEntry,
    row: RowId,
    new_val: &AttributeValue,
    effective_bytes: Option<&[u8]>,
) -> Result<()> {
    let seg = row.seg();
    let attr_id = entry.id;
    let block = row.block_idx();
    let slot = row.slot();
    let chunk = block >> 8;
    let dict = tx.get_column_dict_snapshot(seg, attr_id, chunk)?;
    let effective_view = match effective_bytes {
        Some(bytes) => Some(izzydb_storage::ColumnBlockView::parse(bytes)?),
        None => None,
    };
    let mut builder = ColumnBlockBuilder::new(AttributeType::String);
    for slot_idx in 0..256u16 {
        let s = slot_idx as u8;
        if s == slot {
            if let AttributeValue::String(text) = new_val {
                builder.set_row_field(
                    s,
                    RowFieldRef::Scalar(RawScalar::Str(text.as_bytes())),
                )?;
            }
            continue;
        }
        if let Some(view) = &effective_view
            && view.is_present(s)
        {
            let owned: Vec<u8>;
            let bytes: &[u8] = if view.is_fsst() {
                let table = tx
                    .column_fsst_table(seg, attr_id, chunk)?
                    .ok_or_else(|| {
                        TreeError::CorruptedData(format!(
                            "missing chunk FSST table for FSST-encoded block at seg {seg} attr {attr_id} block {block}"
                        ))
                    })?;
                let comp = view.fsst_bytes_at(s).ok_or_else(|| {
                    TreeError::CorruptedData(
                        "FSST-encoded ColumnBlock present slot missing bytes".into(),
                    )
                })?;
                owned = table.decompress_to_vec(comp)?;
                &owned
            } else if view.is_dict() {
                let dict = dict.as_ref().ok_or_else(|| {
                    TreeError::CorruptedData(format!(
                        "missing chunk dictionary for dictionary-encoded block at seg {seg} attr {attr_id} block {block}"
                    ))
                })?;
                let code = view.get_dict_code(s).ok_or_else(|| {
                    TreeError::CorruptedData(
                        "dictionary-encoded ColumnBlock present slot missing code".into(),
                    )
                })?;
                dict.get(code).ok_or_else(|| {
                    TreeError::CorruptedData(format!(
                        "column dictionary code {code} out of range for seg {seg} attr {attr_id} chunk {chunk}"
                    ))
                })?
            } else {
                view.get_str(s).ok_or_else(|| {
                    TreeError::CorruptedData(
                        "present raw string column slot missing bytes".into(),
                    )
                })?
            };
            builder.set_row_field(s, RowFieldRef::Scalar(RawScalar::Str(bytes)))?;
        }
    }
    let raw_bytes = builder.encode();
    tx.put_column_block(seg, attr_id, block, raw_bytes);
    Ok(())
}

/// Side effects accumulated while staging cell changes, flushed before commit.
///
/// Collects the BSI chunks, leaf rows, and filterable attributes touched by
/// `apply_cell_changes_in_tx` so the caller can rebuild BSIs, refresh leaves, and
/// invalidate posting caches once, after all cells are staged.
///
/// ```text
/// CellChangeCtx { bsi_chunks: {(seg=0, attr=3, chunk=0)}, leaf_rows: [row1],
///                 filterable_attrs: {3} }
/// ```
#[derive(Default)]
pub(crate) struct CellChangeCtx {
    /// `(seg, attr_id, 65,536-row chunk)` BSI chunks to rebuild.
    pub bsi_chunks: BTreeSet<(SegmentId, AttrId, u32)>,
    /// Rows whose leaf-colocated attributes may have changed.
    pub leaf_rows: Vec<RowId>,
    /// Filterable attributes touched (for posting-cache invalidation after commit).
    pub filterable_attrs: BTreeSet<AttrId>,
    /// `(seg, attr_id, 65,536-row chunk)` dictionary chunks touched (invalidated post-commit).
    pub touched_dict_chunks: BTreeSet<(SegmentId, AttrId, u32)>,
}

/// Stage in-place changes for one live `row`.
///
/// Each `(attr_id, new_val)` change (where the value actually differs) stages:
/// a `RowPatch` cell on `cf_records 0x01`; a `ColumnBlockPatch` slot when the segment serves the
/// attribute from `cf_columns`; `SegPostingPatch` membership plus `0x06` count deltas for
/// filterable attributes; and a widen-only `0x12` zone update for ordered attributes.
/// Returns `Ok(true)` when at least one cell changed.
pub(crate) fn apply_cell_changes_in_tx(
    tx: &mut TxContext<'_>,
    schema: &CollectionSchema,
    row: RowId,
    changes: &[(AttrId, AttributeValue)],
    ctx: &mut CellChangeCtx,
) -> Result<bool> {
    if changes.is_empty() {
        return Ok(false);
    }
    let from_columns = seg_serves_columns(tx, row.seg());
    let mut changed = false;
    for &(attr_id, ref new_val) in changes {
        let entry = schema.get_by_id(attr_id).ok_or_else(|| {
            TreeError::CorruptedData(format!("cell change for unknown attr_id {attr_id}"))
        })?;
        if entry.full_text_search.is_some() {
            return Err(TreeError::InvalidSchema(format!(
                "attribute '{}' has full-text search and cannot be column-updated in place",
                entry.name
            )));
        }
        let old_val = read_old_value(tx, entry, row, from_columns)?;
        if attr_values_exact_eq(&old_val, new_val) {
            continue;
        }
        changed = true;

        tx.stage_row_patch(row, attr_id, new_val.clone());
        if from_columns && entry.is_columnar() {
            if entry.dictionary {
                stage_dictionary_column_change(tx, entry, row, new_val, ctx)?;
            } else if entry.fsst {
                stage_fsst_column_change(tx, entry, row, new_val, ctx)?;
            } else {
                tx.stage_column_patch(
                    row.seg(),
                    attr_id,
                    row.block_idx(),
                    entry.attr_type,
                    row.slot(),
                    new_val.clone(),
                );
            }
        }

        if entry.filterable {
            ctx.filterable_attrs.insert(attr_id);
            // Diff old vs new index-key sets so unchanged keys (the presence
            // key on non-null -> non-null changes, unchanged array elements)
            // emit no posting patch or count delta. Both sets come from
            // `extract_index_keys_for_attr`, which sorts/de-duplicates and
            // returns an empty set for `Null`.
            let before: BTreeSet<Vec<u8>> =
                extract_index_keys_for_attr(attr_id, &old_val)?.into_iter().collect();
            let after: BTreeSet<Vec<u8>> =
                extract_index_keys_for_attr(attr_id, new_val)?.into_iter().collect();
            for k in before.difference(&after) {
                tx.adjust_attr_count(k, -1);
                tx.stage_posting_patch(make_posting_key(k, row.seg()), row.local(), false);
            }
            if before != after {
                let ordered_tag = entry
                    .attr_type
                    .is_ordered()
                    .then(|| ordered_type_tag(entry.attr_type).ok())
                    .flatten();
                for k in after.difference(&before) {
                    tx.adjust_attr_count(k, 1);
                    tx.stage_posting_patch(make_posting_key(k, row.seg()), row.local(), true);
                    if k.len() > 3 && ordered_tag == Some(k[2]) {
                        tx.widen_zone(row.seg(), attr_id, k[2], &k[3..])?;
                    }
                }
            }
            if matches!(
                entry.attr_type,
                AttributeType::Int | AttributeType::Uint | AttributeType::Float
            ) {
                ctx.bsi_chunks.insert((
                    row.seg(),
                    attr_id,
                    row.local() / izzydb_storage::bsi::BSI_CHUNK_ROWS,
                ));
            }
            if LeafAttrSpec::is_supported(entry.attr_type) {
                ctx.leaf_rows.push(row);
            }
        }
    }
    Ok(changed)
}

/// Rebuild every affected BSI chunk from the transaction's patched rows.
///
/// Existing BSIs are always refreshed. A missing BSI is built only when
/// `build_missing` is set, the collection enables `bit_sliced_index`, and the segment is
/// sealed with columns; in that case every chunk of an affected `(seg, attr_id)` whose
/// BSI is incomplete is backfilled, so the segment does not silently fall back to
/// postings because untouched chunks lack planes.
pub(crate) fn rebuild_affected_bsi(
    tx: &mut TxContext<'_>,
    schema: &CollectionSchema,
    chunks: &BTreeSet<(SegmentId, AttrId, u32)>,
    build_missing: bool,
    bit_sliced_enabled: bool,
) -> Result<()> {
    use izzydb_storage::bsi::{
        BSI_BASE_PLANE, BSI_CHUNK_ROWS, BSI_PRESENT_PLANE, BsiChunkBuilder, decode_base,
    };

    if chunks.is_empty() {
        return Ok(());
    }
    let spec_ids: HashSet<AttrId> = bsi_specs(schema).iter().map(|s| s.attr_id).collect();

    // Backfill: a newly built BSI covering only the touched chunks would leave the
    // remaining chunks of a multi-chunk (>65,536-row) segment without planes, and
    // `load_bsi_segment` would fall back to postings for the whole segment. When
    // building a missing BSI, expand incomplete (seg, attr_id) pairs to all chunks.
    let mut expanded: BTreeSet<(SegmentId, AttrId, u32)> = chunks.clone();
    if build_missing && bit_sliced_enabled {
        let mut pairs: BTreeSet<(SegmentId, AttrId)> = BTreeSet::new();
        for &(seg, attr_id, _chunk) in chunks {
            if spec_ids.contains(&attr_id) {
                pairs.insert((seg, attr_id));
            }
        }
        for (seg, attr_id) in pairs {
            let Some(meta) = tx.get_seg_meta(seg) else {
                continue;
            };
            if meta.state != SegmentState::Sealed {
                continue;
            }
            let num_chunks = meta.row_count.div_ceil(BSI_CHUNK_ROWS);
            let mut complete = true;
            for chunk in 0..num_chunks {
                if tx
                    .get_bsi_plane_bytes(seg, attr_id, chunk, BSI_BASE_PLANE)?
                    .is_none()
                    || tx
                        .get_bsi_plane_bytes(seg, attr_id, chunk, BSI_PRESENT_PLANE)?
                        .is_none()
                {
                    complete = false;
                    break;
                }
            }
            if !complete {
                for chunk in 0..num_chunks {
                    expanded.insert((seg, attr_id, chunk));
                }
            }
        }
    }

    // Group by (seg, chunk) so each segment range is visited once.
    let mut by_seg_chunk: std::collections::BTreeMap<(SegmentId, u32), Vec<AttrId>> =
        std::collections::BTreeMap::new();
    for &(seg, attr_id, chunk) in &expanded {
        if spec_ids.contains(&attr_id) {
            by_seg_chunk.entry((seg, chunk)).or_default().push(attr_id);
        }
    }

    for ((seg, chunk), attr_ids) in by_seg_chunk {
        let Some(meta) = tx.get_seg_meta(seg) else {
            continue;
        };
        if meta.state != SegmentState::Sealed {
            continue;
        }
        let has_columns = (meta.flags & SEG_FLAG_HAS_COLUMNS) != 0;
        for attr_id in attr_ids {
            let existing_base = tx.get_bsi_plane_bytes(seg, attr_id, chunk, BSI_PRESENT_PLANE)?;
            if existing_base.is_none()
                && (!build_missing || !bit_sliced_enabled || !has_columns)
            {
                continue;
            }
            let old_width = match tx.get_bsi_plane_bytes(seg, attr_id, chunk, BSI_BASE_PLANE)? {
                Some(bytes) => decode_base(&bytes).map_or(0, |(_, w)| w),
                None => 0,
            };
            let lo = chunk.saturating_mul(BSI_CHUNK_ROWS);
            let hi = lo.saturating_add(BSI_CHUNK_ROWS);
            let mut builder = BsiChunkBuilder::new();
            tx.visit_segment_live_rows_in_tx(seg, |row, bytes| {
                if row.local() >= lo && row.local() < hi {
                    let view = RowView::parse(bytes)?;
                    let value = view.get_scalar(attr_id)?;
                    if let Some(ordered) = izzydb_storage::bsi::ordered_value(&value) {
                        builder.insert(row.local() - lo, ordered);
                    }
                }
                Ok(())
            })?;
            let planes = builder.encode_planes();
            let new_width = planes
                .iter()
                .find(|(plane, _)| *plane == BSI_BASE_PLANE)
                .and_then(|(_, bytes)| decode_base(bytes))
                .map_or(0, |(_, w)| w);
            for plane in new_width..old_width {
                tx.delete_bsi_plane_bytes(seg, attr_id, chunk, plane);
            }
            for (plane, bytes) in planes {
                tx.put_bsi_plane_bytes(seg, attr_id, chunk, plane, bytes);
            }
        }
    }
    Ok(())
}

/// Find every leaf containing one of `rows` (one streaming scan of
/// `cf_leaf_entries`) and mark its attribute block dirty for recomputation at
/// commit.
///
/// Leaves are visited zero-copy one at a time (no materialized
/// `Vec<PackedLeafNode>` for the whole tree). Each live slot's stored
/// `RowId` is resolved through the segment snapshot first, so a leaf still
/// holding a pre-compaction (forwarding-segment) `RowId` matches the
/// row's current live `RowId` in `rows`; direct comparison would miss it
/// and leave stale leaf-colocated attributes behind.
pub(crate) fn mark_affected_leaves_dirty(
    tx: &mut TxContext<'_>,
    storage: &izzydb_storage::Storage,
    rows: &[RowId],
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let wanted: HashSet<RowId> = rows.iter().copied().collect();
    let snap = storage.segment_snapshot();
    let dim = storage.dim();
    let padded_dim = storage.padded_dim();
    let rabitq_words = storage.rabitq_words();
    let mut dirty_leaf_ids = Vec::new();
    storage.visit_leaf_nodes_from(0, |leaf_id, bytes| {
        let view = LeafNodeView::parse(bytes, dim, padded_dim, rabitq_words)?;
        let hit = (0..view.slot_cap).any(|slot| {
            view.is_live(slot)
                && snap
                    .resolve_row(view.row_id(slot))
                    .is_some_and(|row| wanted.contains(&row))
        });
        if hit {
            dirty_leaf_ids.push(leaf_id);
        }
        Ok(LeafVisitAction::Continue)
    })?;
    for leaf_id in dirty_leaf_ids {
        tx.mark_leaf_attrs_dirty(leaf_id)?;
    }
    Ok(())
}

/// Invalidate cached postings and chunk dictionaries touched in `ctx`.
pub(crate) fn invalidate_touched_postings(
    storage: &izzydb_storage::Storage,
    ctx: &CellChangeCtx,
) {
    for &attr_id in &ctx.filterable_attrs {
        storage.invalidate_attr_postings(attr_id);
    }
    for &(seg, attr_id, chunk) in &ctx.touched_dict_chunks {
        storage.invalidate_column_dict(seg, attr_id, chunk);
    }
}

/// Point-write `set_columns` / `set_columns_batch` against live documents in place.
pub(crate) fn apply_point_columns_batch(
    coll: &mut Collection,
    updates: &[(DocId, Attributes)],
) -> Result<()> {
    if updates.is_empty() {
        return Ok(());
    }
    let mut doc_ids = Vec::with_capacity(updates.len());
    let mut parsed: Vec<(DocId, Vec<(AttrId, AttributeValue)>)> = Vec::with_capacity(updates.len());
    for (doc_id, attrs) in updates {
        coll.schema().validate_attributes(attrs)?;
        let mut items = Vec::with_capacity(attrs.len());
        for (name, val) in attrs {
            let entry = coll.schema().get_by_name(name).ok_or_else(|| {
                TreeError::InvalidSchema(format!("unknown attribute '{name}'"))
            })?;
            if entry.full_text_search.is_some() {
                return Err(TreeError::InvalidSchema(format!(
                    "attribute '{name}' has full-text search and cannot be column-updated in place"
                )));
            }
            items.push((entry.id, val.clone()));
        }
        items.sort_unstable_by_key(|&(id, _)| id);
        doc_ids.push(*doc_id);
        parsed.push((*doc_id, items));
    }

    let mapped = coll.storage().multi_get_id_map(&doc_ids)?;
    let mut resolved: Vec<(RowId, Vec<(AttrId, AttributeValue)>)> =
        Vec::with_capacity(parsed.len());
    for ((_doc_id, items), opt_row) in parsed.into_iter().zip(mapped) {
        let row = opt_row.ok_or(TreeError::DocumentNotFound(_doc_id))?;
        resolved.push((row, items));
    }
    resolved.sort_by_key(|&(r, _)| r);

    let schema = coll.schema().clone();
    let bit_sliced_enabled = coll.config.bit_sliced_index;
    let has_ann = coll.ann.is_some();
    let (any_changed, committed, ctx) = {
        let mut tx = TxContext::new(
            &coll.storage,
            &mut coll.internal_cache,
            &mut coll.leaf_parent,
            coll.manifest.clone(),
            coll.ann_meta.clone(),
        );
        let mut ctx = CellChangeCtx::default();
        let mut any_changed = false;
        for (row, items) in &resolved {
            if apply_cell_changes_in_tx(&mut tx, &schema, *row, items, &mut ctx)? {
                any_changed = true;
            }
        }
        let committed = if any_changed {
            rebuild_affected_bsi(&mut tx, &schema, &ctx.bsi_chunks, false, bit_sliced_enabled)?;
            if has_ann {
                mark_affected_leaves_dirty(&mut tx, &coll.storage, &ctx.leaf_rows)?;
            }
            let changed_internals = tx.dirty_internal_ids();
            let structural_change = tx.tree_structure_changed();
            let (m, am) = tx.commit()?;
            Some((m, am, changed_internals, structural_change))
        } else {
            None
        };
        (any_changed, committed, ctx)
    };
    if any_changed && let Some((m, am, changed_internals, structural_change)) = committed {
        coll.apply_tx_commit(m, am, &changed_internals, structural_change);
        invalidate_touched_postings(&coll.storage, &ctx);
    }
    Ok(())
}
