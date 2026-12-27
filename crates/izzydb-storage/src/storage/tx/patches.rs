//! Merge-operand staging for in-place cell patches (`cf_records` `0x01`, `cf_columns`,
//! `cf_postings` `0x01`) staged through the transaction overlay.

use std::collections::BTreeMap;
use std::sync::Arc;

use izzydb_core::config::{AttrId, LocalId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, AttributeValue};

use crate::codec::{column_key, encode_row_patch, SegPostingPatch};
use crate::column::{
    ColumnBlockPatch, ColumnDict, ColumnFsstTable, MAX_DICT_BYTES, MAX_DICT_ENTRIES,
};

use super::*;

impl<'a> TxContext<'a> {
    /// Stage one `RowPatch` cell (`attr_id = val`, `Null` clears) for `row`.
    pub fn stage_row_patch(&mut self, row: RowId, attr_id: AttrId, val: AttributeValue) {
        self.dirty_row_patches
            .entry(row)
            .or_default()
            .insert(attr_id, val);
    }

    /// Stage one raw `ColumnBlockPatch` slot update for `(seg, attr_id, block)`.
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
            .or_insert_with(|| StagedColumnPatch {
                attr_type,
                dict_codes: false,
                fsst_codes: false,
                slots: BTreeMap::new(),
                fsst_slots: BTreeMap::new(),
            });
        debug_assert!(
            !entry.dict_codes && !entry.fsst_codes,
            "raw column patch staged on a coded patch block"
        );
        entry.slots.insert(slot, val);
    }

    /// Stage one FSST `ColumnBlockPatch` slot update for `(seg, attr_id, block)`.
    /// `compressed = None` clears the slot to `Null`.
    pub fn stage_column_fsst_patch(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
        attr_type: AttributeType,
        slot: u8,
        compressed: Option<Vec<u8>>,
    ) {
        let key = column_key(seg, attr_id, block);
        let entry = self
            .dirty_column_patches
            .entry(key)
            .or_insert_with(|| StagedColumnPatch {
                attr_type,
                dict_codes: false,
                fsst_codes: true,
                slots: BTreeMap::new(),
                fsst_slots: BTreeMap::new(),
            });
        debug_assert!(
            entry.fsst_codes,
            "FSST column patch staged on a non-FSST patch block"
        );
        entry.fsst_slots.insert(slot, compressed);
    }

    /// Stage one dictionary-code `ColumnBlockPatch` slot update for `(seg, attr_id, block)`.
    /// `code = None` clears the slot to `Null`.
    pub fn stage_column_dict_code_patch(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
        attr_type: AttributeType,
        slot: u8,
        code: Option<u32>,
    ) {
        let key = column_key(seg, attr_id, block);
        let entry = self
            .dirty_column_patches
            .entry(key)
            .or_insert_with(|| StagedColumnPatch {
                attr_type,
                dict_codes: true,
                fsst_codes: false,
                slots: BTreeMap::new(),
                fsst_slots: BTreeMap::new(),
            });
        debug_assert!(
            entry.dict_codes,
            "dictionary-code column patch staged on a raw patch block"
        );
        entry.slots.insert(
            slot,
            code.map(|c| AttributeValue::Uint(c as u64))
                .unwrap_or(AttributeValue::Null),
        );
    }

    /// Stage a fully built chunk dictionary for `(seg, attr_id, chunk)` inside this transaction.
    pub fn put_column_dict(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        dict: ColumnDict,
    ) {
        self.dirty_column_dicts.insert((seg, attr_id, chunk), dict);
    }

    /// Parse and stage an encoded chunk dictionary blob for `(seg, attr_id, chunk)`.
    pub fn put_column_dict_encoded(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let dict = ColumnDict::parse(bytes)?;
        self.put_column_dict(seg, attr_id, chunk, dict);
        Ok(())
    }

    /// Stage a fully built chunk FSST symbol table for `(seg, attr_id, chunk)`.
    pub fn put_column_fsst(&mut self, seg: SegmentId, attr_id: AttrId, chunk: u32, bytes: Vec<u8>) {
        self.dirty_column_fssts
            .insert((seg, attr_id, chunk), Some(bytes));
    }

    /// Parse and stage an encoded chunk FSST symbol-table blob.
    pub fn put_column_fsst_encoded(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        bytes: &[u8],
    ) -> Result<()> {
        ColumnFsstTable::parse(bytes)?;
        self.put_column_fsst(seg, attr_id, chunk, bytes.to_vec());
        Ok(())
    }

    /// Stage deletion of a chunk FSST symbol table (chunk fell back to raw).
    pub fn delete_column_fsst(&mut self, seg: SegmentId, attr_id: AttrId, chunk: u32) {
        self.dirty_column_fssts.insert((seg, attr_id, chunk), None);
    }

    /// Resolve the effective chunk FSST table inside this transaction, overlaying staged
    /// dirty tables (and staged deletions) on committed storage.
    pub fn column_fsst_table(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<Option<Arc<ColumnFsstTable>>> {
        if let Some(staged) = self.dirty_column_fssts.get(&(seg, attr_id, chunk)) {
            return match staged {
                Some(bytes) => Ok(Some(Arc::new(ColumnFsstTable::parse(bytes)?))),
                None => Ok(None),
            };
        }
        self.storage.get_column_fsst(seg, attr_id, chunk)
    }

    /// Whether an effective chunk FSST symbol table exists (dirty or committed).
    pub fn column_fsst_exists(&self, seg: SegmentId, attr_id: AttrId, chunk: u32) -> Result<bool> {
        if let Some(staged) = self.dirty_column_fssts.get(&(seg, attr_id, chunk)) {
            return Ok(staged.is_some());
        }
        Ok(self.storage.get_column_fsst(seg, attr_id, chunk)?.is_some())
    }

    /// Resolve an owned snapshot of the effective chunk dictionary inside this transaction,
    /// overlaying staged dirty dictionaries on committed storage.
    pub fn get_column_dict_snapshot(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<Option<Arc<ColumnDict>>> {
        if let Some(dict) = self.dirty_column_dicts.get(&(seg, attr_id, chunk)) {
            return Ok(Some(Arc::new(dict.clone())));
        }
        self.storage.get_column_dict(seg, attr_id, chunk)
    }

    /// Whether an effective chunk dictionary exists (dirty or committed) for `(seg, attr_id, chunk)`.
    pub fn column_dict_exists(&self, seg: SegmentId, attr_id: AttrId, chunk: u32) -> Result<bool> {
        if self.dirty_column_dicts.contains_key(&(seg, attr_id, chunk)) {
            return Ok(true);
        }
        Ok(self.storage.get_column_dict(seg, attr_id, chunk)?.is_some())
    }

    /// Whether committed `cf_columns` data blocks exist for `(seg, attr_id, chunk)`.
    pub fn column_chunk_has_blocks(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<bool> {
        self.storage.column_chunk_has_blocks(seg, attr_id, chunk)
    }

    /// Resolve one dictionary entry by code from the effective chunk dictionary.
    pub fn column_dict_entry(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        code: u32,
    ) -> Result<Vec<u8>> {
        if let Some(dict) = self.dirty_column_dicts.get(&(seg, attr_id, chunk)) {
            return dict
                .get(code)
                .map(|s| s.to_vec())
                .ok_or_else(|| {
                    TreeError::CorruptedData(format!(
                        "column dictionary code {code} out of range for seg {seg} attr {attr_id} chunk {chunk}"
                    ))
                });
        }
        let Some(dict) = self.storage.get_column_dict(seg, attr_id, chunk)? else {
            return Err(TreeError::CorruptedData(format!(
                "missing column dictionary for seg {seg} attr {attr_id} chunk {chunk}"
            )));
        };
        dict.get(code).map(|s| s.to_vec()).ok_or_else(|| {
            TreeError::CorruptedData(format!(
                "column dictionary code {code} out of range for seg {seg} attr {attr_id} chunk {chunk}"
            ))
        })
    }

    /// Look up `s` in the effective chunk dictionary, appending it to the transaction's dirty
    /// dictionary when absent and within `MAX_DICT_ENTRIES` / `MAX_DICT_BYTES`.
    pub fn lookup_or_append_column_dict_code(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        s: &str,
    ) -> Result<DictCodeOutcome> {
        let key = (seg, attr_id, chunk);
        if let Some(dict) = self.dirty_column_dicts.get_mut(&key) {
            if let Some(code) = dict.find_eq(s.as_bytes()) {
                return Ok(DictCodeOutcome::Found(code));
            }
            if dict.len() >= MAX_DICT_ENTRIES
                || dict.data_len().saturating_add(s.len()) > MAX_DICT_BYTES
            {
                return Ok(DictCodeOutcome::Overflow);
            }
            let code = dict.append(s.as_bytes())?;
            return Ok(DictCodeOutcome::Appended(code));
        }
        let Some(base) = self.storage.get_column_dict(seg, attr_id, chunk)? else {
            return Ok(DictCodeOutcome::Missing);
        };
        if let Some(code) = base.find_eq(s.as_bytes()) {
            return Ok(DictCodeOutcome::Found(code));
        }
        if base.len() >= MAX_DICT_ENTRIES
            || base.data_len().saturating_add(s.len()) > MAX_DICT_BYTES
        {
            return Ok(DictCodeOutcome::Overflow);
        }
        let mut dict = (*base).clone();
        let code = dict.append(s.as_bytes())?;
        self.dirty_column_dicts.insert(key, dict);
        Ok(DictCodeOutcome::Appended(code))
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
        let Some(entry) = self.dirty_column_patches.get(&column_key(seg, attr_id, block)) else {
            return Ok(None);
        };
        if entry.slots.is_empty() && entry.fsst_slots.is_empty() {
            return Ok(None);
        }
        if entry.fsst_codes {
            let updates: Vec<(u8, Option<Vec<u8>>)> = entry
                .fsst_slots
                .iter()
                .map(|(&slot, v)| (slot, v.clone()))
                .collect();
            Ok(Some(ColumnBlockPatch::fsst_patch(&updates).encode()?))
        } else if entry.dict_codes {
            let mut updates: Vec<(u8, Option<u32>)> = Vec::with_capacity(entry.slots.len());
            for (&slot, val) in &entry.slots {
                let code = match val {
                    AttributeValue::Null => None,
                    AttributeValue::Uint(c) if *c <= u32::MAX as u64 => Some(*c as u32),
                    other => {
                        return Err(TreeError::CorruptedData(format!(
                            "staged dictionary column code {other:?} is not a u32"
                        )))
                    }
                };
                updates.push((slot, code));
            }
            Ok(Some(ColumnBlockPatch::dict_patch(&updates).encode()?))
        } else {
            let updates: Vec<(u8, AttributeValue)> = entry
                .slots
                .iter()
                .map(|(&s, v)| (s, v.clone()))
                .collect();
            Ok(Some(
                ColumnBlockPatch::patch(entry.attr_type, &updates).encode()?,
            ))
        }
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
