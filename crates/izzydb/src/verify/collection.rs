//! Top-level collection invariant verification.

use std::collections::{BTreeMap, HashMap, HashSet};
use roaring::RoaringBitmap;
use izzydb_core::config::{
    AttrId, DocId, NodeId, RABITQ_CHUNK_SIZE, RowId, SegmentId, VECTOR_CHUNK_SIZE,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{CollectionConfig, CollectionSchema};
use izzydb_storage::codec::{
    Manifest, NODE_SUMMARY_TAG, REC_ROW_TAG, RowView, SEG_DELETES_TAG, SEG_META_TAG,
    SLAB_DOC_IDS_TAG, SLAB_OPEN_VECTORS_TAG, SLAB_RABITQ_CODES_TAG, SLAB_VECTOR_CHUNKS_TAG,
    SegmentMeta, SegmentState, ZoneEntry, decode_doc_id_block, decode_doc_id_block_key,
    decode_open_vector_key, decode_rabitq_chunk_key, decode_row_key, decode_vector_chunk_key,
};
use izzydb_storage::leaf_attrs::NodeSummary;
use izzydb_storage::node::{AnnMeta, PackedInternalNode, decode_f32_slice};
use izzydb_storage::{
    CF_RECORDS, CF_SLABS, RabitqChunkView, Storage, VectorChunkView,
};
use crate::tree::verify_tree_invariants;
use crate::{CollectionStats, TreeStats};

use super::*;

/// Exhaustively verify every storage, index, and metadata invariant of a v3 [`crate::Collection`].
#[allow(clippy::too_many_arguments)]
pub fn verify_collection_invariants(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    leaf_parent: &HashMap<NodeId, NodeId>,
    mem_manifest: &Manifest,
    mem_ann_meta: Option<&AnnMeta>,
    config: &CollectionConfig,
    mem_schema: &CollectionSchema,
) -> Result<CollectionStats> {
    let disk_schema = storage.get_schema()?.ok_or_else(|| {
        TreeError::InvariantViolation("missing \\x01schema on disk".into())
    })?;
    if &disk_schema != mem_schema {
        return Err(TreeError::InvariantViolation(
            "in-memory CollectionSchema differs from disk".into(),
        ));
    }

    let disk_manifest = storage.get_manifest()?.ok_or_else(|| {
        TreeError::InvariantViolation("missing \\x01manifest on disk".into())
    })?;
    if &disk_manifest != mem_manifest {
        return Err(TreeError::InvariantViolation(
            "in-memory Manifest differs from disk".into(),
        ));
    }
    if disk_manifest.seal_rows != config.segment.seal_rows {
        return Err(TreeError::InvariantViolation(format!(
            "Manifest seal_rows {} != config {}",
            disk_manifest.seal_rows, config.segment.seal_rows
        )));
    }
    if disk_manifest.live_rows > disk_manifest.total_rows {
        return Err(TreeError::InvariantViolation(format!(
            "Manifest live_rows {} > total_rows {}",
            disk_manifest.live_rows, disk_manifest.total_rows
        )));
    }

    // 1. SegmentTable <-> 0x11 <-> 0x10 <-> Manifest consistency + dropped segments exclusion.
    let seg_snap = storage.segment_snapshot();
    let dropped = storage.dropped_segments_snapshot();

    let mut disk_seg_metas: BTreeMap<SegmentId, SegmentMeta> = BTreeMap::new();
    storage.visit_default(&[SEG_META_TAG], |suffix, val| {
        if suffix.len() != 4 {
            return Err(TreeError::InvariantViolation(
                "0x11 SegmentMeta key suffix expected 4 bytes".into(),
            ));
        }
        let seg = SegmentId::from_be_bytes(suffix.try_into().unwrap());
        let meta = SegmentMeta::decode(val)?;
        disk_seg_metas.insert(seg, meta);
        Ok(())
    })?;

    if disk_seg_metas.len() != seg_snap.segments.len() {
        return Err(TreeError::InvariantViolation(format!(
            "disk 0x11 count {} != SegmentTableSnapshot count {}",
            disk_seg_metas.len(),
            seg_snap.segments.len()
        )));
    }

    let mut open_segs = Vec::new();
    let mut visible_live_total = 0u64;
    let mut max_seg_id: Option<SegmentId> = None;

    for (&seg, disk_meta) in &disk_seg_metas {
        if dropped.contains(seg) {
            return Err(TreeError::InvariantViolation(format!(
                "dropped segment {seg} still present in 0x11 / SegmentTable"
            )));
        }
        max_seg_id = Some(max_seg_id.map_or(seg, |m| m.max(seg)));
        let Some(entry) = seg_snap.segments.get(&seg) else {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} present on disk 0x11 but missing in SegmentTable"
            )));
        };
        if &entry.meta != disk_meta {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} SegmentMeta in-memory differs from disk"
            )));
        }
        if disk_meta.state == SegmentState::Building {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} left in SegmentState::Building"
            )));
        }
        if disk_meta.state == SegmentState::Open {
            open_segs.push(seg);
        }
        if entry.is_visible() {
            visible_live_total += (disk_meta.row_count - disk_meta.deleted_count) as u64;
        }
    }

    if let Some(m) = max_seg_id
        && disk_manifest.next_segment_id <= m
    {
        return Err(TreeError::InvariantViolation(format!(
            "Manifest next_segment_id {} <= max segment id {m}",
            disk_manifest.next_segment_id
        )));
    }
    if open_segs.len() > 1 {
        return Err(TreeError::InvariantViolation(format!(
            "multiple Open segments found: {open_segs:?}"
        )));
    }
    if open_segs.first().copied() != disk_manifest.open_segment {
        return Err(TreeError::InvariantViolation(format!(
            "open_segment mismatch: disk 0x11 {:?} vs Manifest {:?}",
            open_segs.first().copied(),
            disk_manifest.open_segment
        )));
    }
    if visible_live_total != disk_manifest.live_rows {
        return Err(TreeError::InvariantViolation(format!(
            "visible segment live rows {visible_live_total} != Manifest.live_rows {}",
            disk_manifest.live_rows
        )));
    }

    let mut disk_deletes: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
    storage.visit_default(&[SEG_DELETES_TAG], |suffix, val| {
        if suffix.len() != 4 {
            return Err(TreeError::InvariantViolation(
                "0x10 deletes key suffix expected 4 bytes".into(),
            ));
        }
        let seg = SegmentId::from_be_bytes(suffix.try_into().unwrap());
        let bm = RoaringBitmap::deserialize_from(val)
            .map_err(|e| TreeError::CorruptedData(format!("seg {seg} 0x10 bitmap: {e}")))?;
        disk_deletes.insert(seg, bm);
        Ok(())
    })?;

    let mut live_by_seg: HashMap<SegmentId, RoaringBitmap> = HashMap::new();
    for (&seg, entry) in &seg_snap.segments {
        let bm_opt = disk_deletes.get(&seg);
        let mem_bm = entry.deleted.as_deref();
        if bm_opt != mem_bm {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} 0x10 bitmap differs from SegmentTable in-memory"
            )));
        }
        let del_len = bm_opt.map_or(0, |b| b.len());
        if del_len != entry.meta.deleted_count as u64 {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} 0x10 bitmap cardinality {del_len} != deleted_count {}",
                entry.meta.deleted_count
            )));
        }
        if let Some(max_del) = bm_opt.and_then(|b| b.max())
            && max_del >= entry.meta.row_count
        {
            return Err(TreeError::InvariantViolation(format!(
                "segment {seg} 0x10 contains local {max_del} >= row_count {}",
                entry.meta.row_count
            )));
        }
        if entry.is_visible() {
            let mut live_bm = RoaringBitmap::new();
            live_bm.insert_range(0..entry.meta.row_count);
            if let Some(del) = bm_opt {
                live_bm -= del;
            }
            live_by_seg.insert(seg, live_bm);
        }
    }

    // 2. ANN invariants (when configured).
    let tree: Option<TreeStats> = match (&config.vector, mem_ann_meta) {
        (Some(vcfg), Some(am)) => Some(verify_tree_invariants(
            storage,
            internal_cache,
            leaf_parent,
            am,
            vcfg,
        )?),
        (Some(_), None) => {
            return Err(TreeError::InvariantViolation(
                "missing in-memory AnnMeta for vector collection".into(),
            ));
        }
        (None, Some(_)) => {
            return Err(TreeError::InvariantViolation(
                "unexpected in-memory AnnMeta for vectorless collection".into(),
            ));
        }
        (None, None) => {
            if storage.get_ann_meta()?.is_some() {
                return Err(TreeError::InvariantViolation(
                    "unexpected \\x01ann_meta on disk for vectorless collection".into(),
                ));
            }
            let open_vec_keys = storage.count_keys_in_cf(Some(CF_SLABS), |k| {
                k.first().copied() == Some(SLAB_OPEN_VECTORS_TAG)
            })?;
            if open_vec_keys != 0 {
                return Err(TreeError::InvariantViolation(format!(
                    "unexpected {open_vec_keys} cf_slabs 0x03 open-vector keys for vectorless collection"
                )));
            }
            let chunk_keys = storage.count_keys_in_cf(Some(CF_SLABS), |k| {
                k.first().copied() == Some(SLAB_VECTOR_CHUNKS_TAG)
            })?;
            if chunk_keys != 0 {
                return Err(TreeError::InvariantViolation(format!(
                    "unexpected {chunk_keys} cf_slabs 0x02 vector-chunk keys for vectorless collection"
                )));
            }
            let rabitq_keys = storage.count_keys_in_cf(Some(CF_SLABS), |k| {
                k.first().copied() == Some(SLAB_RABITQ_CODES_TAG)
            })?;
            if rabitq_keys != 0 {
                return Err(TreeError::InvariantViolation(format!(
                    "unexpected {rabitq_keys} cf_slabs 0x04 rabitq-chunk keys for vectorless collection"
                )));
            }
            None
        }
    };

    // Every cf_slabs key must use one of the known 9-byte tag layouts; unknown tags or
    // malformed lengths outside the per-tag prefix scans below must still fail verification.
    storage.visit_cf_raw(CF_SLABS, |k, _| {
        let Some(&tag) = k.first() else {
            return Err(TreeError::InvariantViolation(
                "cf_slabs empty key".into(),
            ));
        };
        if !matches!(
            tag,
            SLAB_DOC_IDS_TAG
                | SLAB_VECTOR_CHUNKS_TAG
                | SLAB_OPEN_VECTORS_TAG
                | SLAB_RABITQ_CODES_TAG
        ) {
            return Err(TreeError::InvariantViolation(format!(
                "cf_slabs key {:02x?} has unknown tag {tag:#04x}",
                k
            )));
        }
        if k.len() != 9 {
            return Err(TreeError::CorruptedData(format!(
                "cf_slabs key for tag {tag:#04x} expected 9 bytes, got {}",
                k.len()
            )));
        }
        Ok(())
    })?;

    // 3. cf_records 0x01 <-> cf_slabs 0x01 doc-ID blocks <-> default 0x20 id_map bijection & vector presence.
    let mut cf_records_visible: HashMap<RowId, Vec<u8>> = HashMap::new();
    let mut row_counts_per_seg: HashMap<SegmentId, u32> = HashMap::new();
    storage.visit_cf_prefix_raw(CF_RECORDS, &[REC_ROW_TAG], |k, v| {
        let row = decode_row_key(k)?;
        let seg = row.seg();
        if let Some(entry) = seg_snap.segments.get(&seg) {
            if row.local() >= entry.meta.row_count {
                return Err(TreeError::InvariantViolation(format!(
                    "cf_records 0x01 row key {row:?} >= row_count {}",
                    entry.meta.row_count
                )));
            }
            if entry.is_visible() {
                *row_counts_per_seg.entry(seg).or_insert(0) += 1;
                cf_records_visible.insert(row, v.to_vec());
            }
        } else if !dropped.contains(seg) {
            return Err(TreeError::InvariantViolation(format!(
                "cf_records 0x01 row key {row:?} belongs to unknown non-dropped segment"
            )));
        }
        Ok(())
    })?;

    for (&seg, entry) in &seg_snap.segments {
        if entry.is_visible() {
            let cnt = row_counts_per_seg.get(&seg).copied().unwrap_or(0);
            if cnt != entry.meta.row_count {
                return Err(TreeError::InvariantViolation(format!(
                    "visible segment {seg} cf_records 0x01 count {cnt} != row_count {}",
                    entry.meta.row_count
                )));
            }
        }
    }

    let mut row_to_doc_id: HashMap<RowId, DocId> = HashMap::new();
    storage.visit_cf_prefix_raw(CF_SLABS, &[SLAB_DOC_IDS_TAG], |k, v| {
        let (seg, blk) = decode_doc_id_block_key(k)?;
        let Some(entry) = seg_snap.segments.get(&seg) else {
            if dropped.contains(seg) {
                return Ok(());
            }
            return Err(TreeError::InvariantViolation(format!(
                "cf_slabs 0x01 doc-ID block ({seg}, {blk}) belongs to unknown non-dropped segment"
            )));
        };
        if !entry.is_visible() {
            return Ok(());
        }
        let ids = decode_doc_id_block(v)?;
        let base_local = blk * 256;
        let max_slot = (entry.meta.row_count.saturating_sub(base_local)).min(256);
        for slot in 0..max_slot {
            let r = RowId::new(seg, base_local + slot);
            if !entry.deleted.as_ref().is_some_and(|bm| bm.contains(r.local())) {
                row_to_doc_id.insert(r, ids[slot as usize]);
            }
        }
        Ok(())
    })?;

    let mut live_rows: HashMap<RowId, (DocId, Vec<u8>)> =
        HashMap::with_capacity(disk_manifest.live_rows as usize);
    for (&seg, live_bm) in &live_by_seg {
        for local in live_bm.iter() {
            let row = RowId::new(seg, local);
            let bytes = cf_records_visible.remove(&row).ok_or_else(|| {
                TreeError::InvariantViolation(format!(
                    "live row {row:?} missing in cf_records 0x01"
                ))
            })?;
            let doc_id = *row_to_doc_id.get(&row).ok_or_else(|| {
                TreeError::InvariantViolation(format!(
                    "live row {row:?} missing in cf_slabs 0x01 doc-ID block"
                ))
            })?;
            live_rows.insert(row, (doc_id, bytes));
        }
    }

    let id_map = storage.all_id_map()?;
    if id_map.len() != live_rows.len() {
        return Err(TreeError::InvariantViolation(format!(
            "default 0x20 id_map count {} != live_rows count {}",
            id_map.len(),
            live_rows.len()
        )));
    }
    let mut seen_rows_from_id_map: HashSet<RowId> = HashSet::with_capacity(id_map.len());
    for (doc_id, row) in &id_map {
        let Some(&(exp_doc_id, _)) = live_rows.get(row) else {
            return Err(TreeError::InvariantViolation(format!(
                "default 0x20 id_map ({doc_id} -> {row:?}) points to dead, forwarding, or non-existent row"
            )));
        };
        if exp_doc_id != *doc_id {
            return Err(TreeError::InvariantViolation(format!(
                "default 0x20 id_map ({doc_id} -> {row:?}) disagrees with cf_slabs 0x01 doc-ID block ({exp_doc_id})"
            )));
        }
        if !seen_rows_from_id_map.insert(*row) {
            return Err(TreeError::InvariantViolation(format!(
                "duplicate RowId {row:?} target in default 0x20 id_map"
            )));
        }
    }

    if let Some(ref vcfg) = config.vector {
        let dim = vcfg.dim;
        let mut open_vectors: HashMap<RowId, Vec<f32>> = HashMap::new();
        storage.visit_cf_prefix_raw(CF_SLABS, &[SLAB_OPEN_VECTORS_TAG], |k, v| {
            let row = decode_open_vector_key(k)?;
            let seg = row.seg();
            if dropped.contains(seg) {
                return Ok(());
            }
            let Some(entry) = seg_snap.segments.get(&seg) else {
                return Err(TreeError::InvariantViolation(format!(
                    "cf_slabs 0x03 open-vector key {row:?} belongs to unknown non-dropped segment"
                )));
            };
            if matches!(
                entry.meta.state,
                SegmentState::Sealed | SegmentState::Building
            ) {
                return Err(TreeError::InvariantViolation(format!(
                    "sealed/building segment {seg} has per-row open-vector key {row:?} in cf_slabs 0x03"
                )));
            }
            if entry.is_visible() {
                open_vectors.insert(row, decode_f32_slice(v, dim)?);
            }
            Ok(())
        })?;

        let mut chunk_vectors: HashMap<RowId, Vec<f32>> = HashMap::new();
        storage.visit_cf_prefix_raw(CF_SLABS, &[SLAB_VECTOR_CHUNKS_TAG], |k, v| {
            let (seg, chunk_idx) = decode_vector_chunk_key(k)?;
            if dropped.contains(seg) {
                return Ok(());
            }
            let Some(entry) = seg_snap.segments.get(&seg) else {
                return Err(TreeError::InvariantViolation(format!(
                    "cf_slabs 0x02 vector chunk ({seg}, {chunk_idx}) belongs to unknown non-dropped segment"
                )));
            };
            if entry.meta.state == SegmentState::Open {
                return Err(TreeError::InvariantViolation(format!(
                    "open segment {seg} has chunk ({seg}, {chunk_idx}) in cf_slabs 0x02"
                )));
            }
            if entry.is_visible() {
                let base_local = chunk_idx.saturating_mul(VECTOR_CHUNK_SIZE as u32);
                if base_local >= entry.meta.row_count {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_slabs 0x02 vector chunk ({seg}, {chunk_idx}) starts past row_count {}",
                        entry.meta.row_count
                    )));
                }
                let expected_len = (entry.meta.row_count - base_local)
                    .min(VECTOR_CHUNK_SIZE as u32) as usize;
                let view =
                    VectorChunkView::parse(v, dim, storage.vector_dtype())?;
                if view.chunk_len() != expected_len {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_slabs 0x02 vector chunk ({seg}, {chunk_idx}) len {} != expected {expected_len}",
                        view.chunk_len()
                    )));
                }
                let mut mask = view.mask();
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let row = RowId::new(seg, base_local + slot as u32);
                    let vb = view.vector_view(slot).expect("bit set in mask");
                    if chunk_vectors
                        .insert(row, vb.decode_f32(dim)?)
                        .is_some()
                    {
                        return Err(TreeError::InvariantViolation(format!(
                            "duplicate vector {row:?} in cf_slabs 0x02 vector chunk"
                        )));
                    }
                }
            }
            Ok(())
        })?;

        for (&row, (_, raw_bytes)) in &live_rows {
            let view = RowView::parse(raw_bytes)?;
            let seg_entry = seg_snap.segments.get(&row.seg()).ok_or_else(|| {
                TreeError::InvariantViolation(format!("live row {row:?} missing segment"))
            })?;
            let in_open = open_vectors.contains_key(&row);
            let in_chunk = chunk_vectors.contains_key(&row);
            if in_open && in_chunk {
                return Err(TreeError::InvariantViolation(format!(
                    "live row {row:?} present in both cf_slabs 0x03 and 0x02"
                )));
            }
            match seg_entry.meta.state {
                SegmentState::Open => {
                    if in_chunk {
                        return Err(TreeError::InvariantViolation(format!(
                            "open live row {row:?} unexpectedly present in cf_slabs 0x02"
                        )));
                    }
                    if view.has_vector() != in_open {
                        return Err(TreeError::InvariantViolation(format!(
                            "open live row {row:?} RowView.has_vector={} != cf_slabs 0x03 presence",
                            view.has_vector()
                        )));
                    }
                }
                SegmentState::Sealed => {
                    if in_open {
                        return Err(TreeError::InvariantViolation(format!(
                            "sealed live row {row:?} unexpectedly present in cf_slabs 0x03"
                        )));
                    }
                    if view.has_vector() != in_chunk {
                        return Err(TreeError::InvariantViolation(format!(
                            "sealed live row {row:?} RowView.has_vector={} != cf_slabs 0x02 presence",
                            view.has_vector()
                        )));
                    }
                }
                other => {
                    return Err(TreeError::InvariantViolation(format!(
                        "live row {row:?} in non-visible segment state {other:?}"
                    )));
                }
            }
        }

        let rabitq_words = dim.next_power_of_two().max(64) / 64;
        let mut rabitq_present: HashSet<RowId> = HashSet::new();
        storage.visit_cf_prefix_raw(CF_SLABS, &[SLAB_RABITQ_CODES_TAG], |k, v| {
            let (seg, chunk_idx) = decode_rabitq_chunk_key(k)?;
            if dropped.contains(seg) {
                return Ok(());
            }
            let Some(entry) = seg_snap.segments.get(&seg) else {
                return Err(TreeError::InvariantViolation(format!(
                    "cf_slabs 0x04 RaBitQ chunk ({seg}, {chunk_idx}) belongs to unknown non-dropped segment"
                )));
            };
            if entry.meta.state == SegmentState::Open {
                return Err(TreeError::InvariantViolation(format!(
                    "open segment {seg} has chunk ({seg}, {chunk_idx}) in cf_slabs 0x04"
                )));
            }
            if entry.is_visible() {
                let base_local = chunk_idx.saturating_mul(RABITQ_CHUNK_SIZE as u32);
                if base_local >= entry.meta.row_count {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_slabs 0x04 RaBitQ chunk ({seg}, {chunk_idx}) starts past row_count {}",
                        entry.meta.row_count
                    )));
                }
                let expected_len = (entry.meta.row_count - base_local)
                    .min(RABITQ_CHUNK_SIZE as u32) as usize;
                let view = RabitqChunkView::parse(v, rabitq_words)?;
                if view.chunk_len() != expected_len {
                    return Err(TreeError::InvariantViolation(format!(
                        "cf_slabs 0x04 RaBitQ chunk ({seg}, {chunk_idx}) len {} != expected {expected_len}",
                        view.chunk_len()
                    )));
                }
                for slot in 0..expected_len {
                    if view.is_present(slot) {
                        let row = RowId::new(seg, base_local + slot as u32);
                        if !rabitq_present.insert(row) {
                            return Err(TreeError::InvariantViolation(format!(
                                "duplicate slot {row:?} in cf_slabs 0x04 RaBitQ chunks"
                            )));
                        }
                    }
                }
            }
            Ok(())
        })?;
        for (&row, (_, raw_bytes)) in &live_rows {
            let view = RowView::parse(raw_bytes)?;
            let seg_entry = &seg_snap.segments[&row.seg()];
            let in_rabitq = rabitq_present.contains(&row);
            match seg_entry.meta.state {
                SegmentState::Open if in_rabitq => {
                    return Err(TreeError::InvariantViolation(format!(
                        "open live row {row:?} unexpectedly present in cf_slabs 0x04 RaBitQ chunk"
                    )));
                }
                SegmentState::Sealed if view.has_vector() != in_rabitq => {
                    return Err(TreeError::InvariantViolation(format!(
                        "sealed live row {row:?} RowView.has_vector={} != cf_slabs 0x04 RaBitQ chunk presence",
                        view.has_vector()
                    )));
                }
                _ => {}
            }
        }
    }

    // 3a. Node summaries live in `default[0x03 || node_id BE]` and are loaded into the
    // in-memory `NodeSummaryCache` at open.
    let mut disk_summaries: HashMap<NodeId, NodeSummary> = HashMap::new();
    storage.visit_default(&[NODE_SUMMARY_TAG], |suffix, val| {
        if suffix.len() != 4 {
            return Err(TreeError::InvariantViolation(format!(
                "0x03 NodeSummary key suffix expected 4 bytes, got {}",
                suffix.len()
            )));
        }
        let node_id = NodeId::from_be_bytes([suffix[0], suffix[1], suffix[2], suffix[3]]);
        disk_summaries.insert(node_id, NodeSummary::decode(val)?);
        Ok(())
    })?;
    if config.vector.is_none() && !disk_summaries.is_empty() {
        return Err(TreeError::InvariantViolation(format!(
            "unexpected {} default 0x03 node-summary keys for vectorless collection",
            disk_summaries.len()
        )));
    }
    for (node_id, summary) in &disk_summaries {
        match storage.get_node_summary(*node_id) {
            Some(cached) if cached.as_ref() == summary => {}
            Some(cached) => {
                return Err(TreeError::InvariantViolation(format!(
                    "default 0x03 summary for node {node_id} differs from in-memory cache: disk={summary:?} cached={cached:?}"
                )));
            }
            None => {
                return Err(TreeError::InvariantViolation(format!(
                    "default 0x03 summary for node {node_id} missing from in-memory cache"
                )));
            }
        }
    }

    // 3b. Leaf-colocated scalar columns and cached leaf/internal filter summaries.
    if config.vector.is_some() {
        verify_leaf_attrs(storage, mem_schema)?;
    }
    if config.bit_sliced_index {
        verify_bsi(storage, mem_schema, &seg_snap)?;
    }

    // 4. Attribute postings, counts (0x06), zones (0x12), and cf_columns.
    let mut expected_zones: HashMap<(SegmentId, AttrId, u8), ZoneEntry> = HashMap::new();
    let num_posting_bitmaps = verify_inline_attributes_and_columns(
        storage,
        mem_schema,
        &seg_snap,
        &dropped,
        &live_by_seg,
        &live_rows,
        &mut expected_zones,
    )?;

    verify_zones(storage, &seg_snap, &dropped, &expected_zones)?;

    // 6. Full-text index.
    let (num_fts_docs, num_fts_terms, num_fts_postings, num_fts_positions) =
        verify_fts_invariants(storage, mem_schema, &seg_snap, &dropped, &live_by_seg, &live_rows)?;

    Ok(CollectionStats {
        tree,
        num_docs: live_rows.len(),
        num_segments: seg_snap.segments.len(),
        num_posting_bitmaps,
        num_fts_docs,
        num_fts_terms,
        num_fts_postings,
        num_fts_positions,
    })
}
