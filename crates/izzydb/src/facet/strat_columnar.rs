//! Strategy 3: forward `ColumnReader` pass with `RowStoreReader` fallback.

use std::collections::HashMap;
use izzydb_core::config::RowId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::AttributeType;
use izzydb_storage::codec::{RowFieldRef, encode_str_ordered};
use izzydb_storage::column::DictBlockCodes;
use crate::attr_reader::{AttrReader, ColumnReader, RowStoreReader};
use crate::group_by::key::FastHashMap;

use super::*;

fn dict_code_out_of_range(code: u32, dict_len: usize) -> TreeError {
    TreeError::CorruptedData(format!(
        "ColumnBlock dictionary code {code} out of range for dictionary of {dict_len} entries"
    ))
}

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
        let mut dense_counts: Vec<u64> = Vec::new();
        let mut sparse_counts: HashMap<u32, u64> = HashMap::new();
        let mut scratch: Vec<u8> = Vec::new();

        for (ai, acc) in self.accs.iter_mut().enumerate() {
            let mut col_row_ids: Vec<RowId> = Vec::new();
            for (ri, &row) in sorted_rows.iter().enumerate() {
                if col_reader.segment_has_columns(row.seg(), acc.attr_id) {
                    col_row_ids.push(row);
                } else {
                    need_row_store[ri] = true;
                    row_store_attrs[ai] = true;
                }
            }
            if col_row_ids.is_empty() {
                continue;
            }
            let (chunks, fallback_indices) =
                col_reader.load_column_chunks(acc.attr_id, &col_row_ids)?;
            debug_assert!(
                fallback_indices.is_empty(),
                "rows selected by segment_has_columns must load as column chunks"
            );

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
            let is_fsst_attr = env
                .schema
                .get_by_id(acc.attr_id)
                .is_some_and(|e| e.fsst);

            for chunk in &chunks {
                let views = chunk.views()?;
                // A dict+fsst chunk that fell back to FSST (no dictionary, FSST table
                // present) belongs to the compressed-slice path below, not the
                // dictionary path's per-row decode fallback.
                if is_dict_attr
                    && !collect_elems
                    && (chunk.dict().is_some() || !is_fsst_attr || chunk.fsst().is_none())
                {
                    let dict = chunk.dict();
                    let dict_len = dict.map_or(0, |d| d.len());
                    let use_dense = dict.is_some_and(|d| {
                        d.len() <= 4096 || chunk.row_count().saturating_mul(4) >= d.len()
                    });
                    if use_dense {
                        if dense_counts.len() == dict_len {
                            dense_counts.fill(0);
                        } else {
                            dense_counts.clear();
                            dense_counts.resize(dict_len, 0);
                        }
                    }
                    sparse_counts.clear();

                    for (bi, opt_view) in views.iter().enumerate() {
                        let Some(view) = *opt_view else {
                            continue;
                        };
                        let row_range = chunk.row_range(bi);
                        if !acc.need_values {
                            for ri in row_range {
                                let slot = col_row_ids[ri].slot();
                                if view.is_present(slot) {
                                    acc.present += 1;
                                }
                            }
                            continue;
                        }
                        if view.is_dict() {
                            dict.ok_or_else(|| {
                                TreeError::CorruptedData(
                                    "dictionary-encoded ColumnBlock missing chunk dictionary"
                                        .into(),
                                )
                            })?;
                            let codes = view.dict_codes().ok_or_else(|| {
                                TreeError::CorruptedData(
                                    "invalid dictionary ColumnBlock width".into(),
                                )
                            })?;
                            match codes {
                                DictBlockCodes::Empty => continue,
                                DictBlockCodes::Const(code) => {
                                    let mut present_count = 0u64;
                                    for ri in row_range {
                                        let slot = col_row_ids[ri].slot();
                                        if view.is_present(slot) {
                                            present_count += 1;
                                        }
                                    }
                                    acc.present += present_count;
                                    if present_count == 0 {
                                        continue;
                                    }
                                    if code as usize >= dict_len {
                                        return Err(dict_code_out_of_range(code, dict_len));
                                    }
                                    if use_dense {
                                        dense_counts[code as usize] += present_count;
                                    } else {
                                        *sparse_counts.entry(code).or_insert(0) += present_count;
                                    }
                                }
                                DictBlockCodes::U8(bytes) => {
                                    let bounds_check = dict_len < 256;
                                    for ri in row_range {
                                        let slot = col_row_ids[ri].slot();
                                        if !view.is_present(slot) {
                                            continue;
                                        }
                                        acc.present += 1;
                                        let code = bytes[slot as usize] as u32;
                                        if bounds_check && code as usize >= dict_len {
                                            return Err(dict_code_out_of_range(code, dict_len));
                                        }
                                        if use_dense {
                                            dense_counts[code as usize] += 1;
                                        } else {
                                            *sparse_counts.entry(code).or_insert(0) += 1;
                                        }
                                    }
                                }
                                DictBlockCodes::U16(bytes) => {
                                    for ri in row_range {
                                        let slot = col_row_ids[ri].slot();
                                        if !view.is_present(slot) {
                                            continue;
                                        }
                                        acc.present += 1;
                                        let off = slot as usize * 2;
                                        let code = u16::from_le_bytes([
                                            bytes[off],
                                            bytes[off + 1],
                                        ]) as u32;
                                        if code as usize >= dict_len {
                                            return Err(dict_code_out_of_range(code, dict_len));
                                        }
                                        if use_dense {
                                            dense_counts[code as usize] += 1;
                                        } else {
                                            *sparse_counts.entry(code).or_insert(0) += 1;
                                        }
                                    }
                                }
                                DictBlockCodes::U32(bytes) => {
                                    for ri in row_range {
                                        let slot = col_row_ids[ri].slot();
                                        if !view.is_present(slot) {
                                            continue;
                                        }
                                        acc.present += 1;
                                        let off = slot as usize * 4;
                                        let code = u32::from_le_bytes([
                                            bytes[off],
                                            bytes[off + 1],
                                            bytes[off + 2],
                                            bytes[off + 3],
                                        ]);
                                        if code as usize >= dict_len {
                                            return Err(dict_code_out_of_range(code, dict_len));
                                        }
                                        if use_dense {
                                            dense_counts[code as usize] += 1;
                                        } else {
                                            *sparse_counts.entry(code).or_insert(0) += 1;
                                        }
                                    }
                                }
                            }
                        } else {
                            for ri in row_range {
                                let slot = col_row_ids[ri].slot();
                                if !view.is_present(slot) {
                                    continue;
                                }
                                acc.present += 1;
                                view.for_each_encoded_value_with_dict_fsst(
                                    slot,
                                    dict,
                                    chunk.fsst(),
                                    &mut key_buf,
                                    |enc| {
                                        bump(&mut acc.values, enc, 1);
                                    },
                                )?;
                            }
                        }
                    }
                    if acc.need_values
                        && let Some(dict) = dict
                    {
                        if use_dense {
                            for (code, count) in dense_counts.iter().enumerate() {
                                if *count == 0 {
                                    continue;
                                }
                                let bytes = dict.get(code as u32).ok_or_else(|| {
                                    TreeError::CorruptedData(format!(
                                        "column dictionary code {code} out of range"
                                    ))
                                })?;
                                key_buf.clear();
                                encode_str_ordered(bytes, &mut key_buf);
                                bump(&mut acc.values, &key_buf, *count);
                            }
                        } else {
                            for (code, count) in sparse_counts.drain() {
                                let bytes = dict.get(code).ok_or_else(|| {
                                    TreeError::CorruptedData(format!(
                                        "column dictionary code {code} out of range"
                                    ))
                                })?;
                                key_buf.clear();
                                encode_str_ordered(bytes, &mut key_buf);
                                bump(&mut acc.values, &key_buf, count);
                            }
                        }
                    }
                    continue;
                }

                if is_fsst_attr && !collect_elems {
                    // Count within the chunk by borrowed compressed slices (a bijection
                    // under the chunk table), decompressing only distinct buckets at
                    // chunk end — zero per-row allocations.
                    let fsst = chunk.fsst();
                    let mut compressed_counts: FastHashMap<&[u8], u64> = FastHashMap::default();
                    for (bi, opt_view) in views.iter().enumerate() {
                        let Some(view) = *opt_view else {
                            continue;
                        };
                        for ri in chunk.row_range(bi) {
                            let slot = col_row_ids[ri].slot();
                            if !view.is_present(slot) {
                                continue;
                            }
                            acc.present += 1;
                            if !acc.need_values {
                                continue;
                            }
                            if view.is_fsst() {
                                let _ = fsst.ok_or_else(|| {
                                    TreeError::CorruptedData(
                                        "FSST-encoded ColumnBlock missing chunk FSST table"
                                            .into(),
                                    )
                                })?;
                                let comp = view.fsst_bytes_at(slot).ok_or_else(|| {
                                    TreeError::CorruptedData(
                                        "FSST-encoded ColumnBlock present slot missing bytes"
                                            .into(),
                                    )
                                })?;
                                *compressed_counts.entry(comp).or_insert(0) += 1;
                            } else {
                                view.for_each_encoded_value_with_dict_fsst(
                                    slot,
                                    chunk.dict(),
                                    fsst,
                                    &mut key_buf,
                                    |enc| {
                                        bump(&mut acc.values, enc, 1);
                                    },
                                )?;
                            }
                        }
                    }
                    if acc.need_values
                        && let Some(table) = fsst
                    {
                        for (comp, count) in compressed_counts {
                            let decoded = table.decompress_bytes_into(comp, &mut scratch)?;
                            key_buf.clear();
                            encode_str_ordered(decoded, &mut key_buf);
                            bump(&mut acc.values, &key_buf, count);
                        }
                    }
                    continue;
                }

                for (bi, opt_view) in views.iter().enumerate() {
                    let Some(view) = *opt_view else {
                        continue;
                    };
                    for ri in chunk.row_range(bi) {
                        let slot = col_row_ids[ri].slot();
                        if !view.is_present(slot) {
                            continue;
                        }
                        acc.present += 1;
                        if !collect_elems {
                            if acc.need_values {
                                view.for_each_encoded_value_with_dict_fsst(
                                    slot,
                                    chunk.dict(),
                                    chunk.fsst(),
                                    &mut key_buf,
                                    |enc| {
                                        bump(&mut acc.values, enc, 1);
                                    },
                                )?;
                            }
                            continue;
                        }
                        elems.clear();
                        view.for_each_encoded_value_with_dict_fsst(
                            slot,
                            chunk.dict(),
                            chunk.fsst(),
                            &mut key_buf,
                            |enc| {
                                elems.push(enc.to_vec());
                            },
                        )?;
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
