//! Commit of the overlay into a write batch.

use std::sync::Arc;

use izzydb_core::config::{AttrId, NodeId, SegmentId};
use izzydb_core::error::{Result, TreeError};

use crate::codec::{
    ATTR_COUNT_TAG, FTS_DOC_LEN_TAG, Manifest, REC_BSI_TAG, REC_ROW_TAG, RowView,
    SLAB_DOC_IDS_TAG, SLAB_OPEN_VECTORS_TAG, SLAB_RABITQ_CODES_TAG, SLAB_VECTOR_CHUNKS_TAG,
    SegPosting, SegmentState, ZONE_TAG, ZoneEntry, encode_roaring_bitmap, slab_seg_range,
    tagged_seg_range,
};
use crate::leaf_attrs::{LeafAttrBlockBuilder, LeafAttrView, NodeSummary};
use crate::node::AnnMeta;

use crate::storage::batch::StorageBatch;
use crate::storage::segments::SegmentEntry;
use crate::storage::types::map_db_err;
use crate::storage::{CF_COLUMNS, CF_RECORDS, CF_SLABS};

use super::*;

/// Leaf attribute blocks and node summary cache updates produced for one commit.
type LeafAttrStage = (
    Vec<(NodeId, Option<NodeSummary>)>,
    std::collections::HashMap<NodeId, Vec<u8>>,
);

impl<'a> TxContext<'a> {
    // -----------------------------------------------------------------------
    // Commit
    // -----------------------------------------------------------------------

    pub fn delete_zone_entry(&mut self, seg: SegmentId, attr_id: AttrId, tag: u8) {
        self.dirty_zone.remove(&(seg, attr_id, tag));
        self.dirty_zone_deletes.insert((seg, attr_id, tag));
    }

    pub fn set_zone_entry(&mut self, seg: SegmentId, attr_id: AttrId, tag: u8, entry: ZoneEntry) {
        self.dirty_zone_deletes.remove(&(seg, attr_id, tag));
        self.dirty_zone.insert((seg, attr_id, tag), entry);
    }

    pub fn commit(mut self) -> Result<(Manifest, Option<AnnMeta>)> {
        let mut batch = self.storage.new_batch();
        let (summary_updates, leaf_attrs) = self.stage_leaf_attributes(&mut batch)?;
        self.stage_manifest_and_segments(&mut batch)?;
        self.stage_rows_and_tree(&mut batch, &leaf_attrs);
        self.stage_postings_and_zones(&mut batch)?;
        self.stage_attr_counts(&mut batch)?;
        self.stage_fts_writes(&mut batch);
        self.stage_columns(&mut batch);
        self.stage_bsi(&mut batch);
        self.stage_merge_patches(&mut batch)?;

        self.storage.write_batch(batch)?;

        self.flush_caches_after_commit();
        if !summary_updates.is_empty() {
            let mut cache = self
                .storage
                .node_summaries
                .write()
                .expect("node_summaries poisoned");
            for (node_id, summary) in summary_updates {
                match summary {
                    Some(summary) => {
                        cache.insert(node_id, summary);
                    }
                    None => {
                        cache.remove(node_id);
                    }
                }
            }
        }
        Ok((self.manifest, self.ann_meta))
    }

    /// Recompute leaf attribute blocks and leaf/internal filter summaries for every dirty leaf
    /// and its ancestors. Returns the summary cache updates to apply after the batch is written.
    fn stage_leaf_attributes(
        &self,
        batch: &mut StorageBatch<'_>,
    ) -> Result<LeafAttrStage> {
        let specs = self.storage.leaf_attr_specs();
        if specs.is_empty() {
            return Ok((Vec::new(), std::collections::HashMap::new()));
        }
        if self.dirty_leaf.is_empty() && self.dirty_internal.is_empty() {
            return Ok((Vec::new(), std::collections::HashMap::new()));
        }

        let mut updates: std::collections::HashMap<NodeId, Option<NodeSummary>> =
            std::collections::HashMap::new();
        let mut affected_internals: std::collections::HashSet<NodeId> =
            std::collections::HashSet::new();
        let mut leaf_attrs: std::collections::HashMap<NodeId, Vec<u8>> =
            std::collections::HashMap::new();

        let mut dirty_leaf_ids: Vec<NodeId> = self.dirty_leaf.iter().copied().collect();
        dirty_leaf_ids.sort_unstable();

        let mut pending: Vec<(NodeId, Option<NodeId>, usize)> = Vec::new();
        let mut row_slots: std::collections::HashMap<RowId, Vec<(usize, usize)>> =
            std::collections::HashMap::new();

        for leaf_id in dirty_leaf_ids {
            let parent = match self.leaf_nodes.get(&leaf_id).and_then(|o| o.as_ref()) {
                Some(leaf) => {
                    let idx = pending.len();
                    for slot in 0..leaf.slot_cap {
                        if !leaf.is_live(slot) {
                            continue;
                        }
                        let row = leaf.row_id(slot);
                        let resolved = self.resolve_row(row).unwrap_or(row);
                        row_slots.entry(resolved).or_default().push((idx, slot));
                    }
                    pending.push((leaf_id, leaf.parent_id, leaf.slot_cap));
                    leaf.parent_id
                }
                None => {
                    batch.delete_node_summary(leaf_id);
                    updates.insert(leaf_id, None);
                    self.leaf_parent.get(&leaf_id).copied()
                }
            };
            let mut p = parent;
            while let Some(pid) = p {
                affected_internals.insert(pid);
                p = self.internal_node_parent(pid);
            }
        }

        if !pending.is_empty() {
            let mut builders: Vec<LeafAttrBlockBuilder> = pending
                .iter()
                .map(|&(_, _, slot_cap)| LeafAttrBlockBuilder::new(&specs, slot_cap))
                .collect();

            // Apply rows already staged in this transaction directly, then batch every remaining
            // leaf slot's row lookup into one sorted multi-get per chunk.
            let mut to_fetch: Vec<RowId> = Vec::new();
            for (&row, slots) in &row_slots {
                match self.dirty_rows.get(&row) {
                    Some(Some(bytes)) => {
                        let patched;
                        let bytes: &[u8] = match self.row_patch_operand(row) {
                            Some(operand) => {
                                patched = crate::codec::apply_row_patch(
                                    Some(bytes),
                                    &operand?,
                                )?;
                                &patched
                            }
                            None => bytes,
                        };
                        let view = RowView::parse(bytes)?;
                        for &(leaf_idx, slot) in slots {
                            builders[leaf_idx].set_from_row_view(slot, &view)?;
                        }
                    }
                    Some(None) => {}
                    None => to_fetch.push(row),
                }
            }
            to_fetch.sort_unstable();
            to_fetch.dedup();
            for chunk in to_fetch.chunks(4096) {
                let slices = self.storage.multi_get_row_bytes_pinned(chunk)?;
                for (&row, opt_slice) in chunk.iter().zip(slices.iter()) {
                    let Some(slice) = opt_slice.as_ref() else {
                        continue;
                    };
                    let patched;
                    let slice: &[u8] = match self.row_patch_operand(row) {
                        Some(operand) => {
                            patched =
                                crate::codec::apply_row_patch(Some(slice), &operand?)?;
                            &patched
                        }
                        None => slice,
                    };
                    let view = RowView::parse(slice)?;
                    if let Some(slots) = row_slots.get(&row) {
                        for &(leaf_idx, slot) in slots {
                            builders[leaf_idx].set_from_row_view(slot, &view)?;
                        }
                    }
                }
            }

            for ((leaf_id, _, slot_cap), builder) in pending.into_iter().zip(builders) {
                let block = builder.finish();
                let bytes = block.encode();
                let view = LeafAttrView::parse(&bytes)?;
                let summary = NodeSummary::from_leaf(&view, slot_cap as u32);
                batch.put_node_summary(leaf_id, &summary);
                leaf_attrs.insert(leaf_id, bytes);
                updates.insert(leaf_id, Some(summary));
            }
        }

        for &node_id in &self.dirty_internal {
            affected_internals.insert(node_id);
            let mut p = self.internal_node_parent(node_id);
            while let Some(pid) = p {
                affected_internals.insert(pid);
                p = self.internal_node_parent(pid);
            }
        }

        if affected_internals.is_empty() {
            return Ok((updates.into_iter().collect(), leaf_attrs));
        }

        let mut internals: Vec<(u8, NodeId)> = affected_internals
            .into_iter()
            .map(|id| {
                let level = self
                    .internal_node_parent_and_level(id)
                    .map_or(0, |(_, level)| level);
                (level, id)
            })
            .collect();
        internals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, node_id) in internals {
            let node_opt = match self.internal_nodes.get(&node_id) {
                Some(opt) => opt.as_ref(),
                None => self.internal_cache.get(&node_id),
            };
            let Some(node) = node_opt else {
                // A rebuilt tree may reuse an old internal node id for a new leaf. Node
                // summaries share one keyspace, so keep the leaf summary in that case.
                if self
                    .leaf_nodes
                    .get(&node_id)
                    .is_some_and(|opt| opt.is_some())
                {
                    continue;
                }
                batch.delete_node_summary(node_id);
                updates.insert(node_id, None);
                continue;
            };
            let mut summary = NodeSummary {
                row_count: 0,
                attrs: Vec::new(),
                complete: true,
            };
            for &child_id in &node.child_ids {
                if let Some(Some(child)) = updates.get(&child_id) {
                    summary.merge_child(child);
                    continue;
                }
                if updates.get(&child_id).is_some_and(Option::is_none) {
                    summary.complete = false;
                    continue;
                }
                if let Some(child) = self.storage.get_node_summary(child_id) {
                    summary.merge_child(child.as_ref());
                } else {
                    summary.complete = false;
                }
            }
            batch.put_node_summary(node_id, &summary);
            updates.insert(node_id, Some(summary));
        }

        Ok((updates.into_iter().collect(), leaf_attrs))
    }

    fn internal_node_parent(&self, node_id: NodeId) -> Option<NodeId> {
        self.internal_node_parent_and_level(node_id)
            .and_then(|(parent, _)| parent)
    }

    fn internal_node_parent_and_level(&self, node_id: NodeId) -> Option<(Option<NodeId>, u8)> {
        if let Some(opt) = self.internal_nodes.get(&node_id) {
            return opt.as_ref().map(|n| (n.parent_id, n.level));
        }
        self.internal_cache
            .get(&node_id)
            .map(|n| (n.parent_id, n.level))
    }

    fn stage_bsi(&self, batch: &mut StorageBatch<'_>) {
        for (&(attr_id, seg, chunk, plane), opt) in &self.dirty_bsi {
            match opt {
                Some(bytes) => batch.put_bsi_plane(seg, attr_id, chunk, plane, bytes),
                None => batch.delete_bsi_plane(seg, attr_id, chunk, plane),
            }
        }
    }

    fn stage_manifest_and_segments(&self, batch: &mut StorageBatch<'_>) -> Result<()> {
        if self.manifest_dirty {
            batch.put_manifest(&self.manifest);
        }
        if let Some(ref dropped) = self.dirty_dropped_segments {
            batch.put_dropped_segments(&encode_roaring_bitmap(dropped)?);
        }
        for (&seg, opt_meta) in &self.dirty_seg_meta {
            match opt_meta {
                Some(meta) => batch.put_seg_meta(seg, meta),
                None => batch.delete_seg_meta(seg),
            }
        }
        for (&seg, bm) in &self.dirty_seg_deletes {
            if bm.is_empty() {
                batch.delete_seg_deletes(seg);
            } else {
                batch.put_seg_deletes(seg, &encode_roaring_bitmap(bm)?);
            }
        }
        Ok(())
    }

    fn stage_rows_and_tree(
        &self,
        batch: &mut StorageBatch<'_>,
        leaf_attrs: &std::collections::HashMap<NodeId, Vec<u8>>,
    ) {
        if self.ann_meta_dirty
            && let Some(ref meta) = self.ann_meta
        {
            batch.put_ann_meta(meta);
        }
        if let Some(ref ref_vec) = self.dirty_routing_ref {
            batch.put_routing_ref(ref_vec);
        }
        // The persisted centroid graph is a snapshot over leaf centroids/tree shape;
        // invalidate it atomically with any structural tree change so a reopen can
        // never resurrect routing edges into deleted leaves.
        if self.tree_structure_changed() {
            batch.delete_centroid_graph();
        }
        for &node_id in &self.dirty_internal {
            match self.internal_nodes.get(&node_id).and_then(|o| o.as_ref()) {
                Some(node) => batch.put_internal_node(node_id, node),
                None => batch.delete_internal_node(node_id),
            }
        }
        for &leaf_id in &self.dirty_leaf {
            match self.leaf_nodes.get(&leaf_id).and_then(|o| o.as_ref()) {
                Some(leaf) => {
                    let mut leaf = leaf.clone();
                    if let Some(bytes) = leaf_attrs.get(&leaf_id) {
                        leaf.attr_block = bytes.clone();
                    }
                    batch.put_leaf_node(leaf_id, &leaf);
                }
                None => batch.delete_leaf_node(leaf_id),
            }
        }
        for (&doc_id, &opt_row) in &self.dirty_id_map {
            match opt_row {
                Some(row) => batch.put_id_map(doc_id, row),
                None => batch.delete_id_map(doc_id),
            }
        }
        for (&row, opt_bytes) in &self.dirty_rows {
            match opt_bytes {
                Some(bytes) => batch.put_row_bytes(row, bytes),
                None => batch.delete_row(row),
            }
        }
        for (&(seg, block), ids) in &self.dirty_doc_id_blocks {
            batch.put_doc_id_block(seg, block, ids);
        }
        for (&row, opt_vec) in &self.dirty_vectors {
            match opt_vec {
                Some(vec) => batch.put_vector(row, vec),
                None => batch.delete_vector(row),
            }
        }
        for &seg in &self.sealed_vector_chunk_segs {
            if let Some((lo, hi)) = slab_seg_range(SLAB_OPEN_VECTORS_TAG, seg) {
                batch.delete_range_cf(CF_SLABS, &lo, &hi);
            }
        }
        for (&(seg, chunk), bytes) in &self.dirty_vector_chunks {
            batch.put_vector_chunk(seg, chunk, bytes);
        }
        for (&(seg, chunk), bytes) in &self.dirty_rabitq_chunks {
            batch.put_rabitq_chunk(seg, chunk, bytes);
        }
    }

    fn stage_postings_and_zones(&self, batch: &mut StorageBatch<'_>) -> Result<()> {
        if !self.dirty_postings.is_empty() {
            let keys: Vec<Vec<u8>> = self.dirty_postings.keys().cloned().collect();
            let existing = self.storage.multi_get_attr_posting_slices(&keys)?;
            for ((key, delta_bm), opt_slice) in self.dirty_postings.iter().zip(existing) {
                let mut merged = match opt_slice {
                    Some(slice) => SegPosting::decode(&slice)?,
                    None => SegPosting::default(),
                };
                merged.or_bitmap(delta_bm);
                batch.put_attr_posting(key, &merged.encode()?);
            }
        }
        for (&(seg, attr_id, tag), entry) in &self.dirty_zone {
            batch.put_zone_entry(seg, attr_id, tag, entry);
        }
        for &(seg, attr_id, tag) in &self.dirty_zone_deletes {
            batch.delete_zone_entry(seg, attr_id, tag);
        }
        Ok(())
    }

    fn stage_attr_counts(&self, batch: &mut StorageBatch<'_>) -> Result<()> {
        let mut deltas: Vec<(&Vec<u8>, i64)> = self
            .dirty_attr_count_deltas
            .iter()
            .filter(|&(_, &d)| d != 0)
            .map(|(k, &d)| (k, d))
            .collect();
        if deltas.is_empty() {
            return Ok(());
        }
        deltas.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let db_keys: Vec<Vec<u8>> = deltas
            .iter()
            .map(|(k, _)| {
                let mut key = Vec::with_capacity(1 + k.len());
                key.push(ATTR_COUNT_TAG);
                key.extend_from_slice(k);
                key
            })
            .collect();
        let current = self.storage.db.multi_get(db_keys.iter());
        for ((attr_key, delta), cur) in deltas.iter().zip(current) {
            let cur = match cur.map_err(map_db_err)? {
                Some(bytes) => {
                    let arr: [u8; 8] = bytes.as_slice().try_into().map_err(|_| {
                        TreeError::CorruptedData(format!(
                            "attr count expected 8 bytes, got {}",
                            bytes.len()
                        ))
                    })?;
                    u64::from_le_bytes(arr) as i128
                }
                None => 0,
            };
            let next = cur + *delta as i128;
            if next < 0 {
                return Err(TreeError::InvariantViolation(format!(
                    "attr count underflow for key {attr_key:?}: {cur} + {delta}"
                )));
            }
            if next == 0 {
                batch.delete_attr_count(attr_key);
            } else {
                batch.put_attr_count(attr_key, next as u64);
            }
        }
        Ok(())
    }

    fn stage_fts_writes(&self, batch: &mut StorageBatch<'_>) {
        if self.fts_meta_dirty
            && let Some(ref bytes) = self.fts_meta_bytes
        {
            batch.put_fts_meta_bytes(bytes);
        }
        for (key, opt) in &self.dirty_fts_terms {
            match opt {
                Some(bytes) => batch.put_fts_term(key, bytes),
                None => batch.delete_fts_term(key),
            }
        }
        for (&(term_id, chunk), opt) in &self.dirty_fts_skips {
            match opt {
                Some(bytes) => batch.put_fts_skip(term_id, chunk, bytes),
                None => batch.delete_fts_skip(term_id, chunk),
            }
        }
        for (&(term_id, block), opt) in &self.dirty_fts_positions {
            match opt {
                Some(bytes) => batch.put_fts_position(term_id, block, bytes),
                None => batch.delete_fts_position(term_id, block),
            }
        }
        for (&(attr_id, block), opt) in &self.dirty_fts_doc_lens {
            match opt {
                Some(bytes) => batch.put_fts_doc_len(attr_id, block, bytes),
                None => batch.delete_fts_doc_len(attr_id, block),
            }
        }
    }

    fn stage_columns(&self, batch: &mut StorageBatch<'_>) {
        for (key, bytes) in &self.dirty_columns {
            batch.put_column_block(key, bytes);
        }
        for (&(seg, attr_id, chunk), dict) in &self.dirty_column_dicts {
            batch.put_column_dict(seg, attr_id, chunk, &dict.encode());
        }
        for (&(seg, attr_id, chunk), opt) in &self.dirty_column_fssts {
            match opt {
                Some(bytes) => batch.put_column_fsst(seg, attr_id, chunk, bytes),
                None => batch.delete_column_fsst(seg, attr_id, chunk),
            }
        }
    }

    fn stage_merge_patches(&self, batch: &mut StorageBatch<'_>) -> Result<()> {
        for (&row, entries) in &self.dirty_row_patches {
            if entries.is_empty() {
                continue;
            }
            let pairs: Vec<(AttrId, izzydb_core::schema::AttributeValue)> =
                entries.iter().map(|(&id, v)| (id, v.clone())).collect();
            let operand = crate::codec::encode_row_patch(&pairs)?;
            batch.merge_row(row, &operand);
        }
        for (key, entry) in &self.dirty_column_patches {
            if entry.slots.is_empty() && entry.fsst_slots.is_empty() {
                continue;
            }
            if entry.fsst_codes {
                let updates: Vec<(u8, Option<Vec<u8>>)> = entry
                    .fsst_slots
                    .iter()
                    .map(|(&slot, v)| (slot, v.clone()))
                    .collect();
                let operand =
                    crate::column::ColumnBlockPatch::fsst_patch(&updates).encode()?;
                batch.merge_column_block(key, &operand);
            } else if entry.dict_codes {
                let mut updates: Vec<(u8, Option<u32>)> =
                    Vec::with_capacity(entry.slots.len());
                for (&slot, val) in &entry.slots {
                    let code = match val {
                        izzydb_core::schema::AttributeValue::Null => None,
                        izzydb_core::schema::AttributeValue::Uint(c)
                            if *c <= u32::MAX as u64 =>
                        {
                            Some(*c as u32)
                        }
                        other => {
                            return Err(TreeError::CorruptedData(format!(
                                "dirty column dictionary code {other:?} is not a u32"
                            )));
                        }
                    };
                    updates.push((slot, code));
                }
                let operand =
                    crate::column::ColumnBlockPatch::dict_patch(&updates).encode()?;
                batch.merge_column_block(key, &operand);
            } else {
                let updates: Vec<(u8, izzydb_core::schema::AttributeValue)> = entry
                    .slots
                    .iter()
                    .map(|(&s, v)| (s, v.clone()))
                    .collect();
                let operand = crate::column::ColumnBlockPatch::patch(entry.attr_type, &updates)
                    .encode()?;
                batch.merge_column_block(key, &operand);
            }
        }
        for (key, state) in &self.dirty_posting_patches {
            if state.is_empty() {
                continue;
            }
            let operand = super::patches::posting_patch_operand(state);
            batch.merge_attr_posting(key, &operand);
        }
        for &(seg, ref fts_attrs) in &self.retire_segments {
            if let Some(next_seg) = seg.checked_add(1) {
                let lo = seg.to_be_bytes();
                let hi = next_seg.to_be_bytes();
                batch.delete_range_cf(CF_COLUMNS, &lo, &hi);
                for tag in [REC_ROW_TAG, REC_BSI_TAG] {
                    if let Some((rlo, rhi)) = tagged_seg_range(tag, seg) {
                        batch.delete_range_cf(CF_RECORDS, &rlo, &rhi);
                    }
                }
                for tag in [
                    SLAB_DOC_IDS_TAG,
                    SLAB_VECTOR_CHUNKS_TAG,
                    SLAB_OPEN_VECTORS_TAG,
                    SLAB_RABITQ_CODES_TAG,
                ] {
                    if let Some((slo, shi)) = slab_seg_range(tag, seg) {
                        batch.delete_range_cf(CF_SLABS, &slo, &shi);
                    }
                }
                let mut zlo = [0u8; 5];
                zlo[0] = ZONE_TAG;
                zlo[1..5].copy_from_slice(&lo);
                let mut zhi = [0u8; 5];
                zhi[0] = ZONE_TAG;
                zhi[1..5].copy_from_slice(&hi);
                batch.delete_range_default(&zlo, &zhi);

                for &attr_id in fts_attrs {
                    let a = attr_id.to_be_bytes();
                    let mut flo = [0u8; 7];
                    flo[0] = FTS_DOC_LEN_TAG;
                    flo[1..3].copy_from_slice(&a);
                    flo[3..7].copy_from_slice(&lo);
                    let mut fhi = flo;
                    fhi[3..7].copy_from_slice(&hi);
                    batch.delete_range_default(&flo, &fhi);
                }
            }
        }
        Ok(())
    }

    fn flush_caches_after_commit(&mut self) {
        for &(seg, attr_id, chunk) in self.dirty_column_dicts.keys() {
            self.storage.invalidate_column_dict(seg, attr_id, chunk);
        }
        for &(seg, attr_id, chunk) in self.dirty_column_fssts.keys() {
            self.storage.invalidate_column_fsst(seg, attr_id, chunk);
        }
        if let Some(dropped) = self.dirty_dropped_segments.take() {
            *self
                .storage
                .dropped_segments
                .write()
                .expect("dropped_segments poisoned") = Arc::new(dropped);
        }
        if let Some(ref_vec) = self.dirty_routing_ref.take() {
            *self
                .storage
                .routing_ref
                .write()
                .expect("routing_ref poisoned") = Some(Arc::new(ref_vec));
            self.storage
                .rabitq_code_cache
                .write()
                .expect("rabitq_code_cache poisoned")
                .clear();
        }

        if !self.retire_segments.is_empty() {
            let mut zguard = self
                .storage
                .zone_cache
                .write()
                .expect("zone_cache poisoned");
            if let Some(ref mut table_arc) = *zguard {
                let map = Arc::make_mut(table_arc);
                for seg_map in map.values_mut() {
                    for &(seg, _) in &self.retire_segments {
                        seg_map.remove(&seg);
                    }
                }
            }
        }

        if !self.dirty_seg_meta.is_empty() || !self.dirty_seg_deletes.is_empty() {
            let dirty_meta = std::mem::take(&mut self.dirty_seg_meta);
            let mut dirty_del = std::mem::take(&mut self.dirty_seg_deletes);
            let mut retired_segs = Vec::new();
            self.storage.segments.mutate_and_publish(|snap| {
                for (seg, opt_meta) in dirty_meta {
                    match opt_meta {
                        Some(meta) => {
                            let del_arc = dirty_del
                                .remove(&seg)
                                .map(|bm| (!bm.is_empty()).then(|| Arc::new(bm)))
                                .unwrap_or_else(|| {
                                    snap.segments.get(&seg).and_then(|e| e.deleted.clone())
                                });
                            if meta.state == SegmentState::Retired {
                                retired_segs.push(seg);
                            }
                            snap.segments.insert(
                                seg,
                                SegmentEntry {
                                    meta,
                                    deleted: del_arc,
                                },
                            );
                        }
                        None => {
                            retired_segs.push(seg);
                            snap.segments.remove(&seg);
                        }
                    }
                }
                for (seg, bm) in dirty_del {
                    if let Some(entry) = snap.segments.get_mut(&seg) {
                        entry.deleted = (!bm.is_empty()).then(|| Arc::new(bm));
                    }
                }
            });
            if !retired_segs.is_empty() {
                let mut cache = self
                    .storage
                    .doc_id_block_cache
                    .write()
                    .expect("doc_id_block_cache poisoned");
                for &seg in &retired_segs {
                    cache.remove_segment(seg);
                }
                let mut posting_cache = self
                    .storage
                    .attr_posting_cache
                    .write()
                    .expect("attr_posting_cache poisoned");
                for &seg in &retired_segs {
                    posting_cache.remove_segment(seg);
                }
                for &seg in &retired_segs {
                    self.storage.invalidate_segment_column_dicts(seg);
                    self.storage.invalidate_segment_column_fssts(seg);
                }
                let mut rabitq_cache = self
                    .storage
                    .rabitq_code_cache
                    .write()
                    .expect("rabitq_code_cache poisoned");
                for seg in retired_segs {
                    rabitq_cache.remove_segment(seg);
                }
            }
        }

        if !self.dirty_doc_id_blocks.is_empty() {
            let mut cache = self
                .storage
                .doc_id_block_cache
                .write()
                .expect("doc_id_block_cache poisoned");
            for (key, blk) in std::mem::take(&mut self.dirty_doc_id_blocks) {
                cache.insert(key, Arc::from(blk));
            }
        }

        if !self.dirty_zone.is_empty() || !self.dirty_zone_deletes.is_empty() {
            let mut zguard = self
                .storage
                .zone_cache
                .write()
                .expect("zone_cache poisoned");
            if let Some(ref mut table_arc) = *zguard {
                let map = Arc::make_mut(table_arc);
                for (seg, attr_id, tag) in std::mem::take(&mut self.dirty_zone_deletes) {
                    if let Some(seg_map) = map.get_mut(&(attr_id, tag)) {
                        seg_map.remove(&seg);
                    }
                }
                for ((seg, attr_id, tag), entry) in std::mem::take(&mut self.dirty_zone) {
                    map.entry((attr_id, tag)).or_default().insert(seg, entry);
                }
            }
        }

        if !self.dirty_fts_doc_lens.is_empty() {
            let mut cache = self
                .storage
                .fts_doc_lens_cache
                .write()
                .expect("fts_doc_lens_cache poisoned");
            for ((attr_id, block), opt) in std::mem::take(&mut self.dirty_fts_doc_lens) {
                if let Some(table) = cache.get_mut(&attr_id) {
                    let blocks = Arc::make_mut(table);
                    match opt {
                        Some(bytes) => {
                            blocks.insert(block, bytes.into_boxed_slice());
                        }
                        None => {
                            blocks.remove(&block);
                        }
                    }
                }
            }
        }

        for &node_id in &self.dirty_internal {
            match self.internal_nodes.remove(&node_id).flatten() {
                Some(node) => {
                    self.internal_cache.insert(node_id, node);
                }
                None => {
                    self.internal_cache.remove(&node_id);
                }
            }
        }
        for &leaf_id in &self.dirty_leaf {
            match self.leaf_nodes.remove(&leaf_id).flatten() {
                Some(leaf) => {
                    if let Some(pid) = leaf.parent_id {
                        self.leaf_parent.insert(leaf_id, pid);
                    } else {
                        self.leaf_parent.remove(&leaf_id);
                    }
                }
                None => {
                    self.leaf_parent.remove(&leaf_id);
                }
            }
        }
    }
}
