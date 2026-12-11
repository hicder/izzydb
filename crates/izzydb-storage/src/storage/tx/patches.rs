//! Merge-operand staging for in-place cell patches (`cf_rows`, `cf_columns`,
//! `cf_attr_postings`) staged through the transaction overlay.

use izzydb_core::config::{AttrId, LocalId, RowId, SegmentId};
use izzydb_core::error::Result;
use izzydb_core::schema::{AttributeType, AttributeValue};

use crate::codec::{column_key, encode_row_patch, SegPostingPatch};
use crate::column::ColumnBlockPatch;

use super::*;

impl<'a> TxContext<'a> {
    /// Stage one `RowPatch` cell (`attr_id = val`, `Null` clears) for `row`.
    pub fn stage_row_patch(&mut self, row: RowId, attr_id: AttrId, val: AttributeValue) {
        self.dirty_row_patches
            .entry(row)
            .or_default()
            .insert(attr_id, val);
    }

    /// Stage one `ColumnBlockPatch` slot update for `(seg, attr_id, block)`.
    pub fn stage_column_patch(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
        attr_type: AttributeType,
        slot: u8,
        val: AttributeValue,
    ) {
        let key = column_key(seg, attr_id, block);
        let entry = self
            .dirty_column_patches
            .entry(key)
            .or_insert_with(|| (attr_type, Default::default()));
        entry.1.insert(slot, val);
    }

    /// Stage one `SegPostingPatch` membership change (`is_add` inserts, otherwise removes).
    pub fn stage_posting_patch(&mut self, posting_key: Vec<u8>, local: LocalId, is_add: bool) {
        self.dirty_posting_patches
            .entry(posting_key)
            .or_default()
            .insert(local, is_add);
    }

    /// Encode the accumulated `RowPatch` operand for `row`, if any.
    pub fn row_patch_operand(&self, row: RowId) -> Option<Result<Vec<u8>>> {
        let entries = self.dirty_row_patches.get(&row)?;
        let pairs: Vec<(AttrId, AttributeValue)> =
            entries.iter().map(|(&id, v)| (id, v.clone())).collect();
        Some(encode_row_patch(&pairs))
    }

    /// Encode the accumulated `ColumnBlockPatch` operand for `(seg, attr_id, block)`, if any.
    pub fn column_patch_operand(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
    ) -> Result<Option<Vec<u8>>> {
        let Some((attr_type, slots)) =
            self.dirty_column_patches.get(&column_key(seg, attr_id, block))
        else {
            return Ok(None);
        };
        let updates: Vec<(u8, AttributeValue)> =
            slots.iter().map(|(&s, v)| (s, v.clone())).collect();
        Ok(Some(
            ColumnBlockPatch::patch(*attr_type, &updates).encode()?,
        ))
    }

    /// Resolve the effective `cf_columns` block bytes for `(seg, attr_id, block)`,
    /// overlaying staged puts and column patches on the committed value.
    pub fn get_column_block_bytes(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
    ) -> Result<Option<Vec<u8>>> {
        let key = column_key(seg, attr_id, block);
        let operand = self.column_patch_operand(seg, attr_id, block)?;
        let base = match self.dirty_columns.get(&key) {
            Some(bytes) => Some(bytes.clone()),
            None => self
                .storage
                .get_column_block_pinned(seg, attr_id, block)?
                .map(|s| s.to_vec()),
        };
        match operand {
            Some(operand) => Ok(Some(crate::column::apply_column_patch(
                base.as_deref(),
                &operand,
            )?)),
            None => Ok(base),
        }
    }

    /// Resolve the effective BSI plane bytes for `(seg, attr_id, chunk, plane)`
    /// inside this transaction, overlaying staged `dirty_bsi` puts/deletes on
    /// the committed value.
    pub fn get_bsi_plane_bytes(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        plane: u8,
    ) -> Result<Option<Vec<u8>>> {
        if let Some(staged) = self.dirty_bsi.get(&(attr_id, seg, chunk, plane)) {
            return Ok(staged.clone());
        }
        self.storage.get_bsi_plane(seg, attr_id, chunk, plane)
    }

    /// Delete one BSI plane inside this transaction.
    pub fn delete_bsi_plane_bytes(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        plane: u8,
    ) {
        self.dirty_bsi.insert((attr_id, seg, chunk, plane), None);
    }

    /// Mark a leaf's attribute block dirty for recomputation at commit time by
    /// re-staging its (unchanged) node bytes; row patches staged in this transaction
    /// are overlaid when its attribute block is rebuilt.
    pub fn mark_leaf_attrs_dirty(&mut self, leaf_id: izzydb_core::config::NodeId) -> Result<()> {
        if let Some(leaf) = self.try_get_leaf_node(leaf_id)? {
            self.put_leaf_node(leaf_id, leaf);
        }
        Ok(())
    }
}

/// Encode one accumulated `SegPostingPatch` operand from `(local, is_add)` state.
pub(crate) fn posting_patch_operand(
    state: &std::collections::BTreeMap<LocalId, bool>,
) -> Vec<u8> {
    SegPostingPatch::from_ops(state.iter().map(|(&l, &a)| (l, a))).encode()
}
