//! Strategy 3: forward `ColumnReader` pass with `RowStoreReader` fallback.

use std::collections::HashMap;
use izzydb_core::config::{RowId, SegmentId};
use izzydb_core::error::Result;
use izzydb_core::schema::AttributeType;
use izzydb_storage::codec::{RowFieldRef, encode_str_ordered};
use izzydb_storage::column::ColumnBlockView;
use crate::attr_reader::{AttrReader, ColumnReader, RowStoreReader};

use super::*;

impl AttrAccs {
    // ---- Strategy 3: forward `ColumnReader` (sealed) + `RowStoreReader` fallback pass ----

    pub(super) fn accumulate_rows(&mut self, env: &PlanContext<'_>, sorted_rows: &[RowId]) -> Result<()> {
        if self.accs.is_empty() || sorted_rows.is_empty() {
            return Ok(());
        }
        let col_reader = ColumnReader::new(env);
        let mut key_buf: Vec<u8> = Vec::with_capacity(32);
        let mut elems: Vec<Vec<u8>> = Vec::new();
        let mut need_row_store = vec![false; sorted_rows.len()];
        let mut row_store_attrs = vec![false; self.accs.len()];

        for (ai, acc) in self.accs.iter_mut().enumerate() {
            let mut col_rows: Vec<usize> = Vec::new();
            let mut block_coords: Vec<(SegmentId, u32)> = Vec::new();
            for (ri, &row) in sorted_rows.iter().enumerate() {
                if col_reader.segment_has_columns(row.seg(), acc.attr_id) {
                    col_rows.push(ri);
                    let k = (row.seg(), row.block_idx());
                    if block_coords.last().copied() != Some(k) {
                        block_coords.push(k);
                    }
                } else {
                    need_row_store[ri] = true;
                    row_store_attrs[ai] = true;
                }
            }
            if col_rows.is_empty() {
                continue;
            }
            let block_slices = col_reader.fetch_column_slices(acc.attr_id, &block_coords)?;
            let mut block_views: HashMap<(SegmentId, u32), Option<ColumnBlockView<'_>>> =
                HashMap::with_capacity(block_coords.len());
            for (&(seg, block), opt_slice) in block_coords.iter().zip(block_slices.iter()) {
                let parsed = opt_slice
                    .as_ref()
                    .map(|s| ColumnBlockView::parse(s))
                    .transpose()?;
                block_views.insert((seg, block), parsed);
            }

            let is_array = acc.array_ranges.is_empty()
                && matches!(
                    env.schema.get_by_id(acc.attr_id).map(|e| e.attr_type),
                    Some(
                        AttributeType::IntArray
                            | AttributeType::UintArray
                            | AttributeType::StringArray
                    )
                );
            let collect_elems = !acc.array_ranges.is_empty() || is_array;
            let is_dict_attr = env
                .schema
                .get_by_id(acc.attr_id)
                .is_some_and(|e| e.dictionary);

            if is_dict_attr && !collect_elems {
                let mut gi = 0usize;
                while gi < col_rows.len() {
                    let first_row = sorted_rows[col_rows[gi]];
                    let chunk_key = (first_row.seg(), first_row.block_idx() >> 8);
                    let group_start = gi;
                    gi += 1;
                    while gi < col_rows.len() {
                        let r = sorted_rows[col_rows[gi]];
                        if (r.seg(), r.block_idx() >> 8) != chunk_key {
                            break;
                        }
                        gi += 1;
                    }
                    let group = &col_rows[group_start..gi];
                    let dict = env
                        .storage
                        .get_column_dict(chunk_key.0, acc.attr_id, chunk_key.1)?;
                    let dict_len = dict.as_ref().map_or(0, |d| d.len());
                    let use_dense = dict
                        .as_ref()
                        .is_some_and(|d| d.len() <= 4096 || group.len() * 4 >= d.len());
                    let mut dense_counts: Vec<u64> = if use_dense {
                        vec![0u64; dict_len]
                    } else {
                        Vec::new()
                    };
                    let mut sparse_counts: HashMap<u32, u64> = HashMap::new();
                    for &ri in group {
                        let row = sorted_rows[ri];
                        let Some(Some(view)) = block_views.get(&(row.seg(), row.block_idx()))
                        else {
                            continue;
                        };
                        let slot = row.slot();
                        if !view.is_present(slot) {
                            continue;
                        }
                        acc.present += 1;
                        if !acc.need_values {
                            continue;
                        }
                        if view.is_dict() {
                            if dict.is_none() {
                                return Err(izzydb_core::error::TreeError::CorruptedData(
                                    "dictionary-encoded ColumnBlock missing chunk dictionary"
                                        .into(),
                                ));
                            }
                            let code = view.get_dict_code(slot).ok_or_else(|| {
                                izzydb_core::error::TreeError::CorruptedData(
                                    "dictionary-encoded ColumnBlock present slot missing code"
                                        .into(),
                                )
                            })?;
                            if code as usize >= dict_len {
                                return Err(izzydb_core::error::TreeError::CorruptedData(
                                    format!(
                                        "ColumnBlock dictionary code {code} out of range for dictionary of {dict_len} entries"
                                    ),
                                ));
                            }
                            if use_dense {
                                dense_counts[code as usize] += 1;
                            } else {
                                *sparse_counts.entry(code).or_insert(0) += 1;
                            }
                        } else {
                            view.for_each_encoded_value_with_dict(
                                slot,
                                None,
                                &mut key_buf,
                                |enc| {
                                    bump(&mut acc.values, enc, 1);
                                },
                            )?;
                        }
                    }
                    if acc.need_values
                        && let Some(dict) = dict.as_ref()
                    {
                        if use_dense {
                            for (code, count) in dense_counts.iter().enumerate() {
                                if *count == 0 {
                                    continue;
                                }
                                let bytes = dict.get(code as u32).ok_or_else(|| {
                                    izzydb_core::error::TreeError::CorruptedData(format!(
                                        "column dictionary code {code} out of range"
                                    ))
                                })?;
                                key_buf.clear();
                                encode_str_ordered(bytes, &mut key_buf);
                                bump(&mut acc.values, &key_buf, *count);
                            }
                        } else {
                            for (code, count) in sparse_counts {
                                let bytes = dict.get(code).ok_or_else(|| {
                                    izzydb_core::error::TreeError::CorruptedData(format!(
                                        "column dictionary code {code} out of range"
                                    ))
                                })?;
                                key_buf.clear();
                                encode_str_ordered(bytes, &mut key_buf);
                                bump(&mut acc.values, &key_buf, count);
                            }
                        }
                    }
                }
                continue;
            }

            for ri in col_rows {
                let row = sorted_rows[ri];
                let Some(Some(view)) = block_views.get(&(row.seg(), row.block_idx())) else {
                    continue;
                };
                let slot = row.slot();
                if !view.is_present(slot) {
                    continue;
                }
                acc.present += 1;
                if !collect_elems {
                    if acc.need_values {
                        view.for_each_encoded_value(slot, &mut key_buf, |enc| {
                            bump(&mut acc.values, enc, 1);
                        })?;
                    }
                    continue;
                }
                elems.clear();
                view.for_each_encoded_value(slot, &mut key_buf, |enc| {
                    elems.push(enc.to_vec());
                })?;
                for ar in &mut acc.array_ranges {
                    for (b, r) in ar.ranges.iter().enumerate() {
                        if elems.iter().any(|e| r.contains(e)) {
                            ar.counts[b] += 1;
                        }
                    }
                }
                if acc.need_values {
                    elems.sort_unstable();
                    elems.dedup();
                    for e in &elems {
                        bump(&mut acc.values, e, 1);
                    }
                }
            }
        }

        let fallback_rows: Vec<RowId> = sorted_rows
            .iter()
            .zip(need_row_store.iter())
            .filter_map(|(&r, &need)| need.then_some(r))
            .collect();
        if fallback_rows.is_empty() {
            return Ok(());
        }

        let reader = RowStoreReader::new(env.storage);
        reader.read_rows(&fallback_rows, &mut |row, view| {
            for (ai, acc) in self.accs.iter_mut().enumerate() {
                if !row_store_attrs[ai] || col_reader.segment_has_columns(row.seg(), acc.attr_id) {
                    continue;
                }
                let Some(field) = view.get_raw_field(acc.attr_id)? else {
                    continue;
                };
                if field.is_null() {
                    continue;
                }
                acc.present += 1;
                let is_array = !matches!(field, RowFieldRef::Scalar(_));
                if !is_array {
                    if acc.need_values {
                        field.for_each_scalar(|v| {
                            key_buf.clear();
                            v.encode_into(&mut key_buf);
                            bump(&mut acc.values, &key_buf, 1);
                        })?;
                    }
                    continue;
                }
                elems.clear();
                field.for_each_scalar(|v| {
                    let mut k = Vec::with_capacity(16);
                    v.encode_into(&mut k);
                    elems.push(k);
                })?;
                for ar in &mut acc.array_ranges {
                    for (b, r) in ar.ranges.iter().enumerate() {
                        if elems.iter().any(|e| r.contains(e)) {
                            ar.counts[b] += 1;
                        }
                    }
                }
                if acc.need_values {
                    elems.sort_unstable();
                    elems.dedup();
                    for e in &elems {
                        bump(&mut acc.values, e, 1);
                    }
                }
            }
            Ok(())
        })
    }
}
