//! Seal-time and maintenance transposition of inline `cf_records 0x01` into 256-row `cf_columns` blocks.

use std::sync::atomic::{AtomicBool, Ordering};

use izzydb_core::config::{AttrId, ROW_BLOCK_SIZE, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, CollectionSchema};
use izzydb_storage::TxContext;
use izzydb_storage::codec::{RowView, SEG_FLAG_HAS_COLUMNS, SegmentState};
use izzydb_storage::column::{ColumnBlockBuilder, StringChunkColumnBuilder};

static FORCE_ROW_FALLBACK: AtomicBool = AtomicBool::new(false);

/// Test and benchmark switch to force inline column readers to fall back to `cf_records 0x01`.
#[doc(hidden)]
pub fn set_force_column_row_fallback(force: bool) {
    FORCE_ROW_FALLBACK.store(force, Ordering::Relaxed);
}

#[inline]
pub(crate) fn force_row_fallback_enabled() -> bool {
    FORCE_ROW_FALLBACK.load(Ordering::Relaxed)
}

/// Columnar attributes eligible for `cf_columns` within an inline segment.
pub(crate) fn columnar_inline_attrs(schema: &CollectionSchema) -> Vec<(AttrId, AttributeType)> {
    schema
        .entries()
        .iter()
        .filter(|e| e.is_columnar())
        .map(|e| (e.id, e.attr_type))
        .collect()
}

/// Build `cf_columns` blocks for all live rows in `seg` inside `tx`, and set
/// `SegmentMeta.flags |= SEG_FLAG_HAS_COLUMNS`. Idempotent: if `SEG_FLAG_HAS_COLUMNS` is already
/// set, returns `Ok(0)` without rewriting.
pub(crate) fn build_segment_columns_in_tx(
    tx: &mut TxContext<'_>,
    schema: &CollectionSchema,
    seg: SegmentId,
) -> Result<usize> {
    let mut meta = tx.get_seg_meta(seg).ok_or_else(|| {
        TreeError::CorruptedData(format!("build_segment_columns: missing SegmentMeta for {seg}"))
    })?;
    if meta.state != SegmentState::Sealed {
        return Err(TreeError::InvariantViolation(format!(
            "cannot build columns for non-sealed segment {seg} ({:?})",
            meta.state
        )));
    }
    if (meta.flags & SEG_FLAG_HAS_COLUMNS) != 0 {
        return Ok(0);
    }

    let col_attrs = columnar_inline_attrs(schema);
    let mut blocks_written = 0usize;

    if !col_attrs.is_empty() {
        let attr_idx_map = hashbrown_or_vec::AttrSlotMap::new(&col_attrs);
        let is_dict_attr: Vec<bool> = col_attrs
            .iter()
            .map(|&(id, _)| {
                schema
                    .get_by_id(id)
                    .is_some_and(|e| e.dictionary || e.fsst)
            })
            .collect();

        let mut cur_block: Option<u32> = None;
        let mut builders: Vec<ColumnBlockBuilder> = col_attrs
            .iter()
            .map(|&(_, ty)| ColumnBlockBuilder::new(ty))
            .collect();
        let mut dict_builders: Vec<Option<StringChunkColumnBuilder>> =
            (0..col_attrs.len()).map(|_| None).collect();
        let mut staged_blocks: Vec<(AttrId, u32, Vec<u8>)> = Vec::new();
        let mut staged_dicts: Vec<(AttrId, u32, Vec<u8>)> = Vec::new();
        let mut staged_fssts: Vec<(AttrId, u32, Vec<u8>)> = Vec::new();

        let flush_raw_block = |block: u32,
                               builders: &mut Vec<ColumnBlockBuilder>,
                               staged: &mut Vec<(AttrId, u32, Vec<u8>)>| {
            for (idx, &(attr_id, ty)) in col_attrs.iter().enumerate() {
                if is_dict_attr[idx] {
                    builders[idx] = ColumnBlockBuilder::new(ty);
                    continue;
                }
                let b = std::mem::replace(&mut builders[idx], ColumnBlockBuilder::new(ty));
                if b.present_count() > 0 {
                    staged.push((attr_id, block, b.encode()));
                }
            }
        };

        tx.visit_segment_live_rows_in_tx(seg, |row, bytes| {
            let block = row.block_idx();
            let slot = row.slot();
            if cur_block != Some(block)
                && let Some(prev) = cur_block.replace(block)
            {
                flush_raw_block(prev, &mut builders, &mut staged_blocks);
            }
            let view = RowView::parse(bytes)?;
            for i in 0..view.len() {
                let (attr_id, _, _, _) = view.dir_entry(i);
                if let Some(pos) = attr_idx_map.get(attr_id)
                    && let Some(field) = view.get_raw_field(attr_id)?
                {
                    if is_dict_attr[pos] {
                        if field.is_null() {
                            continue;
                        }
                        let chunk = block >> 8;
                        let need_new = dict_builders[pos]
                            .as_ref()
                            .is_none_or(|b| b.chunk() != chunk);
                        if need_new {
                            if let Some(mut old) = dict_builders[pos].take() {
                                let finished = old.finish_chunk()?;
                                for (blk, block_bytes) in finished.blocks {
                                    staged_blocks.push((attr_id, blk, block_bytes));
                                }
                                if let Some((dict_chunk, dict_bytes)) = finished.dict {
                                    staged_dicts.push((attr_id, dict_chunk, dict_bytes));
                                }
                                if let Some((fsst_chunk, fsst_bytes)) = finished.fsst {
                                    staged_fssts.push((attr_id, fsst_chunk, fsst_bytes));
                                }
                            }
                            let entry = schema.get_by_id(attr_id);
                            dict_builders[pos] = Some(StringChunkColumnBuilder::new(
                                chunk,
                                entry.is_some_and(|e| e.dictionary),
                                entry.is_some_and(|e| e.fsst),
                            ));
                        }
                        dict_builders[pos]
                            .as_mut()
                            .unwrap()
                            .push_row_field(block, slot, field)?;
                    } else {
                        builders[pos].set_row_field(slot, field)?;
                    }
                }
            }
            Ok(())
        })?;

        if let Some(last_block) = cur_block.take() {
            flush_raw_block(last_block, &mut builders, &mut staged_blocks);
        }
        for (pos, opt) in dict_builders.iter_mut().enumerate() {
            if let Some(mut old) = opt.take() {
                let attr_id = col_attrs[pos].0;
                let finished = old.finish_chunk()?;
                for (blk, block_bytes) in finished.blocks {
                    staged_blocks.push((attr_id, blk, block_bytes));
                }
                if let Some((dict_chunk, dict_bytes)) = finished.dict {
                    staged_dicts.push((attr_id, dict_chunk, dict_bytes));
                }
                if let Some((fsst_chunk, fsst_bytes)) = finished.fsst {
                    staged_fssts.push((attr_id, fsst_chunk, fsst_bytes));
                }
            }
        }

        blocks_written = staged_blocks.len();
        for (attr_id, block, bytes) in staged_blocks {
            tx.put_column_block(seg, attr_id, block, bytes);
        }
        for (attr_id, chunk, dict_bytes) in staged_dicts {
            tx.put_column_dict_encoded(seg, attr_id, chunk, &dict_bytes)?;
        }
        for (attr_id, chunk, fsst_bytes) in staged_fssts {
            tx.put_column_fsst_encoded(seg, attr_id, chunk, &fsst_bytes)?;
        }
    }

    let _ = ROW_BLOCK_SIZE;
    meta.flags |= SEG_FLAG_HAS_COLUMNS;
    tx.put_seg_meta(seg, meta);
    Ok(blocks_written)
}

mod hashbrown_or_vec {
    use izzydb_core::config::AttrId;
    use izzydb_core::schema::AttributeType;

    pub(super) struct AttrSlotMap {
        entries: Vec<(AttrId, usize)>,
    }

    impl AttrSlotMap {
        pub(super) fn new(col_attrs: &[(AttrId, AttributeType)]) -> Self {
            let mut entries: Vec<(AttrId, usize)> = col_attrs
                .iter()
                .enumerate()
                .map(|(i, &(id, _))| (id, i))
                .collect();
            entries.sort_unstable_by_key(|&(id, _)| id);
            Self { entries }
        }

        #[inline]
        pub(super) fn get(&self, id: AttrId) -> Option<usize> {
            let idx = self.entries.binary_search_by_key(&id, |&(k, _)| k).ok()?;
            Some(self.entries[idx].1)
        }
    }
}
