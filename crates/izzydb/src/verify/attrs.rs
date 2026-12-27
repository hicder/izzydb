//! Inline attribute and column verification.

use std::collections::HashMap;
use std::sync::Arc;
use roaring::RoaringBitmap;
use izzydb_core::config::{
    AttrId, DocId, ROW_BLOCK_SIZE, RowId, SegmentId,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::Liveness;
use izzydb_core::schema::{AttributeType, CollectionSchema};
use izzydb_storage::codec::{
    ATTR_COUNT_TAG, COLUMN_DICT_CHUNK_BLOCKS, COLUMN_FSST_CHUNK_BLOCKS, POSTING_ATTR_TAG,
    SEG_FLAG_HAS_COLUMNS, SegPosting, TAG_BOOL,
    TAG_PRESENT, ZoneEntry, decode_column_dict_key, decode_column_fsst_key,
    decode_row_entries,
    extract_index_keys_from_entries, is_column_dict_key, is_column_fsst_key,
    make_posting_key, split_posting_key, RowView,
};
use izzydb_storage::column::{ColumnBlockView, ColumnDict, ColumnFsstTable};
use izzydb_storage::leaf_attrs::{
    LeafAttrSpec, LeafAttrValue, LeafAttrView, NodeSummary,
};
use izzydb_storage::{
    CF_COLUMNS, CF_POSTINGS, Storage,
};


pub(super) fn verify_inline_attributes_and_columns(
    storage: &Storage,
    schema: &CollectionSchema,
    seg_snap: &izzydb_storage::SegmentTableSnapshot,
    dropped: &RoaringBitmap,
    live_by_seg: &HashMap<SegmentId, RoaringBitmap>,
    live_rows: &HashMap<RowId, (DocId, Vec<u8>)>,
    expected_zones: &mut HashMap<(SegmentId, AttrId, u8), ZoneEntry>,
) -> Result<usize> {
    let mut expected_postings: HashMap<Vec<u8>, RoaringBitmap> = HashMap::new();
    let mut expected_counts: HashMap<Vec<u8>, u64> = HashMap::new();

    for (&row, (_, raw_bytes)) in live_rows {
        let entries = decode_row_entries(raw_bytes)?;
        let keys = extract_index_keys_from_entries(schema, &entries)?;
        let seg = row.seg();
        let local = row.local();
        for ak in keys {
            *expected_counts.entry(ak.clone()).or_insert(0) += 1;
            let pkey = make_posting_key(&ak, seg);
            expected_postings.entry(pkey).or_default().insert(local);
            let aid = u16::from_be_bytes([ak[0], ak[1]]);
            let tag = ak[2];
            if ak.len() > 3
                && tag != TAG_PRESENT
                && tag != TAG_BOOL
                && schema.get_by_id(aid).is_some_and(|e| e.attr_type.is_ordered())
            {
                let z = expected_zones
                    .entry((seg, aid, tag))
                    .or_insert_with(|| ZoneEntry::singleton(&ak[3..]));
                z.widen(&ak[3..]);
            }
        }
    }

    let mut visible_disk_postings: HashMap<Vec<u8>, RoaringBitmap> = HashMap::new();
    storage.visit_cf_prefix_raw(CF_POSTINGS, &[POSTING_ATTR_TAG], |k, v| {
        let (_, seg) = split_posting_key(k)?;
        if dropped.contains(seg) {
            return Ok(());
        }
        let Some(entry) = seg_snap.segments.get(&seg) else {
            return Err(TreeError::InvariantViolation(format!(
                "cf_postings 0x01 references unknown non-dropped segment {seg}"
            )));
        };
        if !entry.is_visible() {
            return Ok(());
        }
        let sp = SegPosting::decode(v)?;
        let mut live_bm = sp.into_bitmap();
        if let Some(live_seg) = live_by_seg.get(&seg) {
            live_bm &= live_seg;
        } else {
            live_bm.clear();
        }
        if !live_bm.is_empty() {
            visible_disk_postings.insert(k.to_vec(), live_bm);
        }
        Ok(())
    })?;

    if visible_disk_postings != expected_postings {
        return Err(TreeError::InvariantViolation(format!(
            "cf_postings 0x01 (∩ live) mismatch: disk visible non-empty={} vs expected={}",
            visible_disk_postings.len(),
            expected_postings.len()
        )));
    }

    let mut disk_counts: HashMap<Vec<u8>, u64> = HashMap::new();
    storage.visit_default(&[ATTR_COUNT_TAG], |k, v| {
        if v.len() != 8 {
            return Err(TreeError::CorruptedData("0x06 count expected 8 bytes".into()));
        }
        let cnt = u64::from_le_bytes(v.try_into().unwrap());
        if cnt > 0 {
            disk_counts.insert(k.to_vec(), cnt);
        }
        Ok(())
    })?;
    if disk_counts != expected_counts {
        return Err(TreeError::InvariantViolation(format!(
            "0x06 inline attribute counts mismatch: disk={} vs expected={}",
            disk_counts.len(),
            expected_counts.len()
        )));
    }

    // Verify cf_columns blocks against live cf_records 0x01 row values for segments with
    // SEG_FLAG_HAS_COLUMNS.
    let col_attrs: Vec<(AttrId, izzydb_core::schema::AttributeType)> = schema
        .entries()
        .iter()
        .filter(|e| e.is_columnar())
        .map(|e| (e.id, e.attr_type))
        .collect();
    if !col_attrs.is_empty() {
        let dict_attr_ids: std::collections::HashSet<AttrId> = schema
            .entries()
            .iter()
            .filter(|e| e.dictionary)
            .map(|e| e.id)
            .collect();
        let fsst_attr_ids: std::collections::HashSet<AttrId> = schema
            .entries()
            .iter()
            .filter(|e| e.fsst)
            .map(|e| e.id)
            .collect();
        let mut col_blocks: HashMap<(SegmentId, AttrId, u32), Vec<u8>> = HashMap::new();
        let mut col_dicts: HashMap<(SegmentId, AttrId, u32), Arc<ColumnDict>> = HashMap::new();
        let mut col_fssts: HashMap<(SegmentId, AttrId, u32), Arc<ColumnFsstTable>> =
            HashMap::new();
        storage.visit_cf_raw(CF_COLUMNS, |k, v| {
            if k.len() != 10 {
                return Err(TreeError::InvariantViolation(
                    "cf_columns key expected 10 bytes".into(),
                ));
            }
            let seg = SegmentId::from_be_bytes(k[0..4].try_into().unwrap());
            if dropped.contains(seg) {
                return Ok(());
            }
            let Some(entry) = seg_snap.segments.get(&seg) else {
                return Err(TreeError::InvariantViolation(format!(
                    "cf_columns key references unknown segment {seg}"
                )));
            };
            if entry.is_visible() {
                if is_column_fsst_key(k) {
                    let (_, aid, chunk) = decode_column_fsst_key(k)?;
                    if !fsst_attr_ids.contains(&aid) {
                        return Err(TreeError::InvariantViolation(format!(
                            "cf_columns FSST key for non-FSST attribute {aid} in segment {seg}"
                        )));
                    }
                    let chunk_rows = COLUMN_FSST_CHUNK_BLOCKS * ROW_BLOCK_SIZE as u32;
                    let row_count = entry.meta.row_count;
                    if row_count == 0
                        || chunk >= row_count.div_ceil(chunk_rows)
                    {
                        return Err(TreeError::InvariantViolation(format!(
                            "cf_columns FSST chunk {chunk} out of range for seg {seg} with {row_count} rows"
                        )));
                    }
                    let table = ColumnFsstTable::parse(v).map_err(|e| {
                        TreeError::InvariantViolation(format!(
                            "invalid cf_columns FSST table at seg {seg} attr {aid} chunk {chunk}: {e}"
                        ))
                    })?;
                    col_fssts.insert((seg, aid, chunk), Arc::new(table));
                } else if is_column_dict_key(k) {
                    let (_, aid, chunk) = decode_column_dict_key(k)?;
                    if !dict_attr_ids.contains(&aid) {
                        return Err(TreeError::InvariantViolation(format!(
                            "cf_columns dictionary key for non-dictionary attribute {aid} in segment {seg}"
                        )));
                    }
                    let chunk_rows = COLUMN_DICT_CHUNK_BLOCKS * ROW_BLOCK_SIZE as u32;
                    let row_count = entry.meta.row_count;
                    if row_count == 0
                        || chunk >= row_count.div_ceil(chunk_rows)
                    {
                        return Err(TreeError::InvariantViolation(format!(
                            "cf_columns dictionary chunk {chunk} out of range for seg {seg} with {row_count} rows"
                        )));
                    }
                    let dict = ColumnDict::parse(v).map_err(|e| {
                        TreeError::InvariantViolation(format!(
                            "invalid cf_columns dictionary at seg {seg} attr {aid} chunk {chunk}: {e}"
                        ))
                    })?;
                    col_dicts.insert((seg, aid, chunk), Arc::new(dict));
                } else {
                    let aid = u16::from_be_bytes([k[4], k[5]]);
                    let blk = u32::from_be_bytes(k[6..10].try_into().unwrap());
                    col_blocks.insert((seg, aid, blk), v.to_vec());
                }
            }
            Ok(())
        })?;

        // Structurally validate every visible dictionary-coded block: its attribute must be
        // dictionary-enabled and every present slot's code must resolve in the chunk dictionary.
        for (&(seg, aid, blk), bytes) in &col_blocks {
            let Some(seg_entry) = seg_snap.segments.get(&seg) else {
                continue;
            };
            if (seg_entry.meta.flags & SEG_FLAG_HAS_COLUMNS) == 0 {
                continue;
            }
            let bv = ColumnBlockView::parse(bytes)?;
            if bv.is_fsst() {
                if !fsst_attr_ids.contains(&aid) {
                    return Err(TreeError::InvariantViolation(format!(
                        "FSST-encoded cf_columns block for non-FSST attribute {aid} at seg {seg} block {blk}"
                    )));
                }
                if !col_fssts.contains_key(&(seg, aid, blk >> 8)) {
                    return Err(TreeError::InvariantViolation(format!(
                        "FSST-encoded cf_columns block at seg {seg} attr {aid} block {blk} missing chunk FSST table"
                    )));
                }
                continue;
            }
            if !bv.is_dict() {
                continue;
            }
            if !dict_attr_ids.contains(&aid) {
                return Err(TreeError::InvariantViolation(format!(
                    "dictionary-encoded cf_columns block for non-dictionary attribute {aid} at seg {seg} block {blk}"
                )));
            }
            let dict = col_dicts.get(&(seg, aid, blk >> 8)).ok_or_else(|| {
                TreeError::InvariantViolation(format!(
                    "dictionary-encoded cf_columns block at seg {seg} attr {aid} block {blk} missing chunk dictionary"
                ))
            })?;
            for slot in 0..ROW_BLOCK_SIZE {
                let slot_u8 = slot as u8;
                if !bv.is_present(slot_u8) {
                    continue;
                }
                let code = bv.get_dict_code(slot_u8).ok_or_else(|| {
                    TreeError::InvariantViolation(format!(
                        "dictionary-encoded cf_columns block at seg {seg} attr {aid} block {blk} slot {slot} missing code"
                    ))
                })?;
                if dict.get(code).is_none() {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_columns dictionary code {code} out of range at seg {seg} attr {aid} block {blk} slot {slot} (dict len {})",
                        dict.len()
                    )));
                }
            }
        }

        for (&row, (_, raw_bytes)) in live_rows {
            let Some(seg_entry) = seg_snap.segments.get(&row.seg()) else {
                continue;
            };
            if (seg_entry.meta.flags & SEG_FLAG_HAS_COLUMNS) == 0 {
                continue;
            }
            let view = RowView::parse(raw_bytes)?;
            let blk = row.block_idx();
            let slot = row.slot();
            for &(aid, _) in &col_attrs {
                let row_val = view.decode_field(aid)?;
                let col_val = if let Some(bbytes) = col_blocks.get(&(row.seg(), aid, blk)) {
                    let bv = ColumnBlockView::parse(bbytes)?;
                    if !bv.is_present(slot) {
                        None
                    } else if bv.is_dict() {
                        let dict = col_dicts.get(&(row.seg(), aid, blk >> 8)).ok_or_else(|| {
                            TreeError::InvariantViolation(format!(
                                "dictionary-encoded cf_columns block at {row:?} attr_id={aid} missing chunk dictionary"
                            ))
                        })?;
                        Some(bv.decode_attr_value_with_dict(slot, Some(dict.as_ref()))?)
                    } else if bv.is_fsst() {
                        let table = col_fssts.get(&(row.seg(), aid, blk >> 8)).ok_or_else(|| {
                            TreeError::InvariantViolation(format!(
                                "FSST-encoded cf_columns block at {row:?} attr_id={aid} missing chunk FSST table"
                            ))
                        })?;
                        Some(bv.decode_attr_value_with_dict_fsst(
                            slot,
                            None,
                            Some(table.as_ref()),
                        )?)
                    } else {
                        Some(bv.decode_attr_value(slot)?)
                    }
                } else {
                    None
                };
                if row_val != col_val {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_columns mismatch at {row:?} attr_id={aid}: row={row_val:?} vs col={col_val:?}"
                    )));
                }
            }
        }
    }

    Ok(visible_disk_postings.len())
}

/// Verify the structural integrity of every visible `cf_records` 0x02 BSI chunk.
///
/// BSI planes are built per sealed segment, so dropped or non-visible segments may still carry
/// stale keys until RocksDB compaction reclaims them. For visible segments this checks that
/// every chunk has exactly one decodable base and presence record, that value planes decode to
/// the expected fixed width, and that the chunk index fits the segment row count.
pub(super) fn verify_bsi(
    storage: &Storage,
    schema: &CollectionSchema,
    seg_snap: &izzydb_storage::SegmentTableSnapshot,
) -> Result<()> {
    use izzydb_storage::bsi::{
        BSI_BASE_PLANE, BSI_CHUNK_ROWS, BSI_MAX_VALUE_PLANES, BSI_PRESENT_PLANE, decode_base,
        decode_plane,
    };

    let eligible: std::collections::HashMap<AttrId, ()> = schema
        .entries()
        .iter()
        .filter(|e| {
            e.filterable
                && matches!(
                    e.attr_type,
                    AttributeType::Int | AttributeType::Uint | AttributeType::Float
                )
        })
        .map(|e| (e.id, ()))
        .collect();
    if eligible.is_empty() {
        return Ok(());
    }

    let mut chunks: std::collections::HashMap<(SegmentId, AttrId, u32), (bool, bool)> =
        std::collections::HashMap::new();
    storage.visit_bsi_planes(|seg, attr_id, chunk, plane, bytes| {
        if !seg_snap.is_visible_segment(seg) {
            return Ok(());
        }
        if !eligible.contains_key(&attr_id) {
            return Err(TreeError::InvariantViolation(format!(
                "cf_records 0x02 BSI plane for non-BSI attribute {attr_id} in segment {seg}"
            )));
        }
        let entry = chunks.entry((seg, attr_id, chunk)).or_default();
        match plane {
            BSI_BASE_PLANE => {
                if decode_base(bytes).is_none() {
                    return Err(TreeError::InvariantViolation(format!(
                        "invalid cf_records 0x02 BSI base record for seg {seg} attr {attr_id} chunk {chunk}"
                    )));
                }
                entry.0 = true;
            }
            BSI_PRESENT_PLANE => {
                if decode_plane(bytes).is_none() {
                    return Err(TreeError::InvariantViolation(format!(
                        "invalid cf_records 0x02 BSI presence plane for seg {seg} attr {attr_id} chunk {chunk}"
                    )));
                }
                entry.1 = true;
            }
            p if p < BSI_MAX_VALUE_PLANES => {
                if decode_plane(bytes).is_none() {
                    return Err(TreeError::InvariantViolation(format!(
                        "invalid cf_records 0x02 BSI value plane {p} for seg {seg} attr {attr_id} chunk {chunk}"
                    )));
                }
            }
            other => {
                return Err(TreeError::InvariantViolation(format!(
                    "unknown cf_records 0x02 BSI plane {other} for seg {seg} attr {attr_id} chunk {chunk}"
                )));
            }
        }
        Ok(())
    })?;

    for ((seg, attr_id, chunk), (has_base, has_present)) in chunks {
        if !has_base || !has_present {
            return Err(TreeError::InvariantViolation(format!(
                "cf_records 0x02 BSI chunk seg {seg} attr {attr_id} chunk {chunk} missing base/presence"
            )));
        }
        let row_count = seg_snap.segment_row_count(seg).unwrap_or(0);
        let expected_chunks = row_count.div_ceil(BSI_CHUNK_ROWS).max(1);
        if chunk >= expected_chunks {
            return Err(TreeError::InvariantViolation(format!(
                "cf_records 0x02 BSI chunk {chunk} out of range for seg {seg} with {row_count} rows"
            )));
        }
    }
    Ok(())
}

/// Verify leaf-colocated scalar columns and the in-memory leaf/internal filter summaries.
///
/// For every leaf slot, the value stored in the trailing leaf scalar block must equal the value
/// decoded from `cf_records` 0x01 rows, and every cached summary must equal the rollup of its
/// children.
pub(super) fn verify_leaf_attrs(storage: &Storage, schema: &CollectionSchema) -> Result<()> {
    let specs: Vec<LeafAttrSpec> = schema
        .entries()
        .iter()
        .filter(|e| {
            e.filterable
                && LeafAttrSpec::is_supported(e.attr_type)
        })
        .map(|e| LeafAttrSpec {
            attr_id: e.id,
            attr_type: e.attr_type,
        })
        .collect();
    if specs.is_empty() {
        return Ok(());
    }

    let leaves = storage.all_leaf_nodes()?;
    let seg_snap = storage.segment_snapshot();
    for (leaf_id, leaf) in &leaves {
        if leaf.slot_cap == 0 {
            continue;
        }
        if leaf.attr_block.is_empty() {
            // The leaf predates the colocated attribute block (schema evolution). Its rows have
            // no values for the newly declared attributes, so there is nothing to compare.
            continue;
        }
        let block = izzydb_storage::leaf_attrs::LeafAttrBlock::decode(&leaf.attr_block)?;
        for spec in &specs {
            let Some(col) = block.column(spec.attr_id) else {
                // Older leaves may predate a newly declared attribute; treat it as absent.
                continue;
            };
            for slot in 0..leaf.slot_cap {
                if !leaf.is_live(slot) {
                    continue;
                }
                let row = leaf.row_id(slot);
                let resolved = seg_snap.resolve_row(row).unwrap_or(row);
                let expected = match storage.get_row_bytes(resolved)? {
                    Some(row_bytes) => {
                        let view = RowView::parse(&row_bytes)?;
                        view.decode_field(spec.attr_id)?
                    }
                    None => None,
                };
                let actual = col.value_at(slot);
                let matches = match (&expected, actual) {
                    (None, None) => true,
                    (Some(izzydb_core::schema::AttributeValue::Bool(v)), Some(LeafAttrValue::Bool(a))) => {
                        *v == a
                    }
                    (Some(izzydb_core::schema::AttributeValue::Int(v)), Some(LeafAttrValue::Int(a))) => {
                        *v == a
                    }
                    (Some(izzydb_core::schema::AttributeValue::Uint(v)), Some(LeafAttrValue::Uint(a))) => {
                        *v == a
                    }
                    (Some(izzydb_core::schema::AttributeValue::Float(v)), Some(LeafAttrValue::Float(a))) => {
                        !v.is_nan() && !a.is_nan() && *v == a
                    }
                    _ => false,
                };
                if !matches {
                    return Err(TreeError::InvariantViolation(format!(
                        "leaf scalar mismatch at leaf {leaf_id} slot {slot} attr {}: row={expected:?} leaf={actual:?}",
                        spec.attr_id
                    )));
                }
            }
        }

        let view = LeafAttrView::parse(&leaf.attr_block)?;
        let expected_summary = NodeSummary::from_leaf(&view, leaf.slot_cap as u32);
        match storage.get_node_summary(*leaf_id) {
            Some(actual) if actual.as_ref() == &expected_summary => {}
            Some(actual) => {
                return Err(TreeError::InvariantViolation(format!(
                    "leaf {leaf_id} summary mismatch: cached={actual:?} expected={expected_summary:?}"
                )));
            }
            None => {
                return Err(TreeError::InvariantViolation(format!(
                    "missing node summary for leaf {leaf_id} (parent={:?}, slot_cap={}, live={})",
                    leaf.parent_id, leaf.slot_cap, leaf.live_count
                )));
            }
        }
    }

    for (node_id, node) in storage.all_internal_nodes()? {
        let mut expected = NodeSummary {
            row_count: 0,
            attrs: Vec::new(),
            complete: true,
        };
        let mut missing_child = false;
        for &child in &node.child_ids {
            match storage.get_node_summary(child) {
                Some(child_summary) => expected.merge_child(&child_summary),
                None => {
                    expected.complete = false;
                    missing_child = true;
                }
            }
        }
        if missing_child {
            // A child that predates the summary feature makes the rollup unverifiable.
            continue;
        }
        match storage.get_node_summary(node_id) {
            Some(actual) if actual.as_ref() == &expected => {}
            Some(actual) => {
                return Err(TreeError::InvariantViolation(format!(
                    "internal node {node_id} summary mismatch: cached={actual:?} expected={expected:?}"
                )));
            }
            None => {
                return Err(TreeError::InvariantViolation(format!(
                    "missing node summary for internal node {node_id}"
                )));
            }
        }
    }
    Ok(())
}
