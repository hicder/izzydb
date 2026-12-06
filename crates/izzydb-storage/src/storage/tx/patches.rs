//! In-place merge-operand overlay: `RowPatch`, `ColumnBlockPatch`, and `SegPostingPatch`.
//!
//! Unlike `dirty_rows` / `dirty_columns` / `dirty_postings`, which stage whole values, these
//! stage RocksDB `Merge` operands so a point column update never rewrites the full row, column
//! block, or posting. Operands for the same key collapse in memory (last writer wins) before they
//! are handed to the write batch.


use izzydb_core::config::{AttrId, NodeId, RowId, SegmentId};
use izzydb_core::error::Result;

use crate::codec::{
    SegPostingPatch, column_key, full_merge_row_patches, partial_merge_row_patches,
};
use crate::column::{ColumnBlockPatch, ColumnPatchMode};
use crate::storage::batch::StorageBatch;

use super::*;

impl<'a> TxContext<'a> {
    /// Stage a `RowPatch` operand for `row`; later operands for the same row override earlier ones
    /// per attribute. [`TxContext::get_row_bytes`] reflects the patch immediately.
    pub fn merge_row_patch(&mut self, row: RowId, patch: Vec<u8>) -> Result<()> {
        let combined = match self.dirty_row_patches.get(&row) {
            Some(prev) => partial_merge_row_patches([prev.as_slice(), patch.as_slice()])?,
            None => patch,
        };
        self.dirty_row_patches.insert(row, combined);
        Ok(())
    }

    /// Stage a `ColumnBlockPatch` for `(seg, attr_id, block)`, collapsing with any earlier patch
    /// staged for the same block in this transaction.
    pub fn merge_column_patch(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
        patch: ColumnBlockPatch,
    ) -> Result<()> {
        let key = column_key(seg, attr_id, block);
        let combined = match self.dirty_column_patches.remove(&key) {
            Some(prev) => {
                let bytes = crate::column::partial_merge_column_blocks([
                    prev.encode().as_slice(),
                    patch.encode().as_slice(),
                ])?;
                ColumnBlockPatch::decode(&bytes)?
            }
            None => patch,
        };
        self.dirty_column_patches.insert(key, combined);
        Ok(())
    }

    /// Stage a `SegPostingPatch` for the full `cf_attr_postings` key `posting_key`. Per local,
    /// the last staged operation wins, whether it comes from this call or an earlier one in the
    /// same transaction. Cost is `O(patch size)`, independent of how much is already staged.
    pub fn merge_posting_patch(&mut self, posting_key: Vec<u8>, patch: SegPostingPatch) {
        let state = self.dirty_posting_patches.entry(posting_key).or_default();
        for &l in &patch.rem {
            state.insert(l, false);
        }
        for &l in &patch.add {
            state.insert(l, true);
        }
    }

    /// Stage deletion of one BSI plane inside this transaction.
    pub fn delete_bsi_plane_bytes(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        plane: u8,
    ) {
        self.dirty_bsi.insert((attr_id, seg, chunk, plane), None);
    }

    /// Load `leaf_id` into the transaction overlay and mark it dirty so its leaf-colocated
    /// attribute block and node summaries are recomputed from `cf_rows` at commit.
    pub fn mark_leaf_attrs_dirty(&mut self, leaf_id: NodeId) -> Result<()> {
        if self.try_get_leaf_node(leaf_id)?.is_some() {
            self.dirty_leaf.insert(leaf_id);
        }
        Ok(())
    }

    /// Resolve row bytes with this transaction's staged `RowPatch` applied on top of `base`.
    pub(super) fn apply_row_patch_overlay(
        &self,
        row: RowId,
        base: Option<Vec<u8>>,
    ) -> Result<Option<Vec<u8>>> {
        let Some(patch) = self.dirty_row_patches.get(&row) else {
            return Ok(base);
        };
        let Some(base) = base else {
            return Ok(None);
        };
        Ok(Some(full_merge_row_patches(Some(&base), [patch.as_slice()])?))
    }

    /// Stage this transaction's merge operands into `batch` (after every full-value write).
    pub(super) fn stage_patches(&self, batch: &mut StorageBatch<'_>) {
        for (&row, patch) in &self.dirty_row_patches {
            batch.merge_row(row, patch);
        }
        for (key, patch) in &self.dirty_column_patches {
            if patch.mode == ColumnPatchMode::Patch && patch.updates.is_empty() {
                continue;
            }
            batch.merge_column_block(key, &patch.encode());
        }
        for (key, state) in &self.dirty_posting_patches {
            let add = state.iter().filter(|&(_, &p)| p).map(|(&l, _)| l);
            let rem = state.iter().filter(|&(_, &p)| !p).map(|(&l, _)| l);
            let patch = SegPostingPatch::new(add, rem);
            if !patch.is_empty() {
                batch.merge_attr_posting(key, &patch.encode());
            }
        }
    }
}
