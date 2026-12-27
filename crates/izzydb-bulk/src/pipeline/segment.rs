//! Per-segment immutable SST emission.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rayon::prelude::*;
use roaring::RoaringBitmap;

use izzydb::bsi_codec::{BSI_CHUNK_ROWS, BsiChunkBuilder, bsi_key, ordered_value};
use izzydb::codec::{
    RowView, SEG_FLAG_HAS_COLUMNS, SEG_FLAG_HAS_VECTORS, SegPosting, SegmentMeta, SegmentState,
    TAG_BOOL, TAG_PRESENT, ZoneEntry, column_dict_key, column_fsst_key, column_key,
    decode_row_entries,
    doc_id_block_key, encode_doc_id_block, extract_index_keys_from_entries, make_posting_key,
    rabitq_chunk_key, row_key, vector_chunk_key,
};
use izzydb::config::{
    AttrId, DocId, LocalId, RABITQ_CHUNK_SIZE, ROW_BLOCK_SIZE, RowBlock, RowId, SegmentConfig,
    SegmentId, VECTOR_CHUNK_SIZE, VectorStorageDtype,
};
use izzydb::error::Result;
use izzydb::fts::{AttrFtsStats, DocLenBlock, FtsAnalyzer, ReusableBuffer, TermRecord};
use izzydb::node::decode_f32_into;
use izzydb::rabitq::{EncodeScratch, RabitqQuantizer};
use izzydb::schema::{AttributeType, AttributeValue, CollectionSchema, FullTextSearchConfig};
use izzydb::storage::{
    CF_COLUMNS, CF_POSTINGS, CF_RECORDS, CF_SLABS, DEFAULT_CF_NAME,
    cf_options_for, default_sst_block_cache, doc_key,
};
use izzydb_storage::{RabitqChunkBuilder, VectorChunkBuilder};
use izzydb_storage::column::{ColumnBlockBuilder, StringChunkColumnBuilder};

use crate::common::parquet_reader::{MappedFile, StagedData, decode_staged_doc, read_doc_id_at};
use crate::common::sorter::{ExternalSorter, KvItem};
use crate::common::sst::{SstFileInfo, SstSink};

use super::*;

/// Emit per-segment immutable SSTs for segments `[start_seg .. start_seg + num_segs)`.
#[allow(clippy::too_many_arguments)]
pub fn emit_segment_range_ssts(
    bundle_dir: &Path,
    stage_dir: &Path,
    staged: &StagedData,
    schema: &CollectionSchema,
    seg_cfg: &SegmentConfig,
    start_seg: SegmentId,
    num_segs: u32,
    has_vectors: bool,
    dim: usize,
    vector_dtype: VectorStorageDtype,
    rabitq_ctx: Option<(&RabitqQuantizer, &[f32])>,
    existing_fts_terms: &HashMap<(AttrId, String), TermRecord>,
    fts_next_term_id_init: u32,
    emit_id_map_sst: bool,
    is_append_mode: bool,
    vectors_mmap: &[u8],
    dense_vectors: Option<&[u8]>,
    doc_ids_mmap: &[u8],
    dense_doc_ids: Option<&[u8]>,
    docs_idx_mmap: &[u8],
    docs_shards: &[MappedFile],
    target_sst_bytes: u64,
    memory_budget_bytes: usize,
    bit_sliced_index: bool,
    pool: &rayon::ThreadPool,
) -> Result<SegmentPassOutputs> {
    let block_cache = default_sst_block_cache();
    let n_docs = staged.docs_imported as usize;
    let seal_rows = seg_cfg.seal_rows as usize;
    let rows_by_row_id_path = staged
        .rows_by_row_id_path
        .as_deref()
        .unwrap_or(&staged.rows_by_doc_id_path);
    let rows_by_row_id_mmap = MappedFile::open(rows_by_row_id_path)?;
    let empty_schema_row: Option<Vec<u8>> = if schema.entries().is_empty() {
        Some(crate::common::parquet_reader::encode_staged_doc(
            schema,
            &izzydb::schema::Attributes::new(),
            has_vectors,
        )?)
    } else {
        None
    };
    // The staged-row lookup is only skippable when every consumer has dense
    // data: doc ids, vectors, and (for non-empty schemas) the doc payload.
    // `bulk_append` and vectorless imports pass no dense files, so an empty
    // schema must still resolve `staged_row` per row.
    let need_staged_row = empty_schema_row.is_none()
        || dense_doc_ids.is_none()
        || (has_vectors && dense_vectors.is_none());

    let has_attr_index = schema.entries().iter().any(|e| e.filterable);
    let has_fts = schema.has_fts();
    let bsi_specs: Vec<(AttrId, AttributeType)> = if bit_sliced_index {
        schema
            .entries()
            .iter()
            .filter(|e| {
                e.filterable
                    && matches!(
                        e.attr_type,
                        AttributeType::Int | AttributeType::Uint | AttributeType::Float
                    )
            })
            .map(|e| (e.id, e.attr_type))
            .collect()
    } else {
        Vec::new()
    };

    let mut col_attrs: Vec<(AttrId, AttributeType)> = if seg_cfg.defer_column_build {
        Vec::new()
    } else {
        schema
            .entries()
            .iter()
            .filter(|e| e.is_columnar())
            .map(|e| (e.id, e.attr_type))
            .collect()
    };
    col_attrs.sort_unstable_by_key(|&(id, _)| id);
    let is_dict_col: Vec<bool> = col_attrs
        .iter()
        .map(|&(id, _)| {
            schema
                .get_by_id(id)
                .is_some_and(|e| e.dictionary || e.fsst)
        })
        .collect();

    let mut fts_attrs: Vec<(AttrId, &FullTextSearchConfig)> = schema
        .fts_entries()
        .map(|e| (e.id, e.full_text_search.as_ref().unwrap()))
        .collect();
    fts_attrs.sort_unstable_by_key(|&(id, _)| id);

    let num_workers = pool.current_num_threads().min(num_segs as usize).max(1);
    let segs_per_worker = (num_segs as usize).div_ceil(num_workers);
    let seg_ranges: Vec<(u32, u32)> = (0..num_segs)
        .step_by(segs_per_worker)
        .map(|s| {
            let s_u32 = s;
            let e_u32 = (s + segs_per_worker as u32).min(num_segs);
            (s_u32, e_u32)
        })
        .collect();

    let mut active_sorters = 0usize;
    if has_attr_index {
        active_sorters += 2;
    }
    if emit_id_map_sst {
        active_sorters += 1;
    }
    if has_fts {
        active_sorters += 1;
    }
    let per_sorter_budget = memory_budget_bytes
        .checked_div(active_sorters)
        .map_or(memory_budget_bytes, |b| b.max(1024 * 1024));

    let attr_postings_sorter = if has_attr_index {
        Some(ExternalSorter::<KvItem>::new(
            "attr_postings",
            stage_dir.join("runs_attr_postings"),
            per_sorter_budget,
            seg_ranges.len(),
        )?)
    } else {
        None
    };
    let attr_counts_sorter = if has_attr_index {
        Some(ExternalSorter::<CountDeltaItem>::new(
            "attr_counts",
            stage_dir.join("runs_attr_counts"),
            per_sorter_budget,
            seg_ranges.len(),
        )?)
    } else {
        None
    };

    let fts_sorter = if has_fts && !fts_attrs.is_empty() {
        Some(ExternalSorter::<FtsPostingItem>::new(
            "fts_postings",
            stage_dir.join("runs_fts_postings"),
            per_sorter_budget,
            seg_ranges.len(),
        )?)
    } else {
        None
    };

    let id_map_sorter = if emit_id_map_sst {
        Some(ExternalSorter::<KvItem>::new(
            "id_map",
            stage_dir.join("runs_id_map"),
            per_sorter_budget,
            seg_ranges.len(),
        )?)
    } else {
        None
    };
    let records_opts = cf_options_for(CF_RECORDS, &block_cache)?;
    let slabs_opts = cf_options_for(CF_SLABS, &block_cache)?;
    let cols_opts = cf_options_for(CF_COLUMNS, &block_cache)?;

    let worker_results: Vec<WorkerSegAccum> = pool.install(|| -> Result<Vec<_>> {
        seg_ranges
            .par_iter()
            .enumerate()
            .map(|(w_idx, &(rel_s, rel_e))| {
                let mut accum = WorkerSegAccum {
                    fts_stats: vec![AttrFtsStats::default(); fts_attrs.len()],
                    ..Default::default()
                };

                let mut id_map_shard = id_map_sorter.as_ref().map(|sorter| sorter.shard());

                let mut rows_sink = SstSink::new(
                    bundle_dir.to_path_buf(),
                    CF_RECORDS,
                    &records_opts,
                    target_sst_bytes,
                    format!("{CF_RECORDS}/rows-part-{w_idx:02}"),
                );
                let mut vec_chunks_sink = if has_vectors {
                    Some(SstSink::new(
                        bundle_dir.to_path_buf(),
                        CF_SLABS,
                        &slabs_opts,
                        target_sst_bytes,
                        format!("{CF_SLABS}/vec-chunks-part-{w_idx:02}"),
                    ))
                } else {
                    None
                };
                let mut rabitq_chunks_sink = if rabitq_ctx.is_some() {
                    Some(SstSink::new(
                        bundle_dir.to_path_buf(),
                        CF_SLABS,
                        &slabs_opts,
                        target_sst_bytes,
                        format!("{CF_SLABS}/rabitq-part-{w_idx:02}"),
                    ))
                } else {
                    None
                };
                let mut doc_ids_sink = SstSink::new(
                    bundle_dir.to_path_buf(),
                    CF_SLABS,
                    &slabs_opts,
                    target_sst_bytes,
                    format!("{CF_SLABS}/doc-ids-part-{w_idx:02}"),
                );
                let mut cols_sink = if !col_attrs.is_empty() {
                    Some(SstSink::new(
                        bundle_dir.to_path_buf(),
                        CF_COLUMNS,
                        &cols_opts,
                        target_sst_bytes,
                        format!("{CF_COLUMNS}/part-{w_idx:02}"),
                    ))
                } else {
                    None
                };
                let mut bsi_sink = if !bsi_specs.is_empty() {
                    Some(SstSink::new(
                        bundle_dir.to_path_buf(),
                        CF_RECORDS,
                        &records_opts,
                        target_sst_bytes,
                        format!("{CF_RECORDS}/bsi-part-{w_idx:02}"),
                    ))
                } else {
                    None
                };

                let mut attr_p_shard = attr_postings_sorter.as_ref().map(|s| s.shard());
                let mut attr_c_shard = attr_counts_sorter.as_ref().map(|s| s.shard());
                let mut fts_shard = fts_sorter.as_ref().map(|s| s.shard());

                let col_attr_slot: HashMap<AttrId, usize> = col_attrs
                    .iter()
                    .enumerate()
                    .map(|(i, &(id, _))| (id, i))
                    .collect();
                let fts_attr_slot: HashMap<AttrId, usize> = fts_attrs
                    .iter()
                    .enumerate()
                    .map(|(i, &(id, _))| (id, i))
                    .collect();
                let fts_analyzers: Vec<FtsAnalyzer> = fts_attrs
                    .iter()
                    .map(|&(_, cfg)| FtsAnalyzer::new(cfg.clone()))
                    .collect();
                let mut fts_buf = ReusableBuffer::new();

                let rows_bytes = rows_by_row_id_mmap.as_bytes();
                let seg_flags = (if has_vectors { SEG_FLAG_HAS_VECTORS } else { 0 })
                    | (if !seg_cfg.defer_column_build {
                        SEG_FLAG_HAS_COLUMNS
                    } else {
                        0
                    });
                let vec_byte_len = dim * 4;

                for rel_seg in rel_s..rel_e {
                    let seg = start_seg + rel_seg;
                    let ord_start = (rel_seg as usize) * seal_rows;
                    let ord_end = ((rel_seg as usize + 1) * seal_rows).min(n_docs);
                    let seg_rows = ord_end - ord_start;

                    let mut seg_inline_postings: BTreeMap<Vec<u8>, RoaringBitmap> = BTreeMap::new();
                    let mut seg_zones: HashMap<(AttrId, u8), ZoneEntry> = HashMap::new();

                    let mut seg_col_blocks: Vec<Vec<(u32, Vec<u8>)>> =
                        vec![Vec::new(); col_attrs.len()];
                    let mut seg_col_dicts: Vec<Vec<(u32, Vec<u8>)>> =
                        vec![Vec::new(); col_attrs.len()];
                    let mut seg_col_fssts: Vec<Vec<(u32, Vec<u8>)>> =
                        vec![Vec::new(); col_attrs.len()];
                    let mut dict_builders: Vec<Option<StringChunkColumnBuilder>> =
                        (0..col_attrs.len()).map(|_| None).collect();

                    let mut cur_blk = u32::MAX;
                    let mut doc_id_blk = [0u64; ROW_BLOCK_SIZE];
                    let mut col_builders: Vec<ColumnBlockBuilder> = col_attrs
                        .iter()
                        .map(|&(_, ty)| ColumnBlockBuilder::new(ty))
                        .collect();
                    let mut dl_arrs: Vec<[u32; ROW_BLOCK_SIZE]> =
                        vec![[0u32; ROW_BLOCK_SIZE]; fts_attrs.len()];
                    let mut blk_row_count = 0usize;

                    let mut bsi_chunk = u32::MAX;
                    let mut bsi_builders: Vec<BsiChunkBuilder> = Vec::new();
                    let mut bsi_planes: BTreeMap<(AttrId, u32, u8), Vec<u8>> = BTreeMap::new();
                    let mut cur_vchunk = 0u32;
                    let mut vec_chunk_builder = VectorChunkBuilder::new(dim, vector_dtype);
                    let rabitq_words = rabitq_ctx.map_or(0, |(q, _)| q.num_words());
                    let mut cur_rchunk = 0u32;
                    let mut rabitq_chunk_builder = RabitqChunkBuilder::new(rabitq_words);
                    let mut rabitq_scratch = EncodeScratch::default();
                    let mut rabitq_nibbles = vec![0u8; rabitq_ctx.map_or(0, |(q, _)| q.padded_dim() / 2)];
                    let mut rabitq_vec_buf = vec![0.0f32; dim];

                    let flush_block =
                        |blk: u32,
                         row_cnt: usize,
                         doc_id_blk: &mut [DocId; ROW_BLOCK_SIZE],
                         col_builders: &mut Vec<ColumnBlockBuilder>,
                         dl_arrs: &mut Vec<[u32; ROW_BLOCK_SIZE]>,
                         seg_col_blocks: &mut [Vec<(u32, Vec<u8>)>],
                         doc_ids_sink: &mut SstSink<'_>,
                         doc_len_blocks: &mut Vec<(AttrId, RowBlock, Vec<u8>)>|
                         -> Result<()> {
                            if blk == u32::MAX {
                                return Ok(());
                            }
                            doc_ids_sink.put(
                                &doc_id_block_key(seg, blk),
                                &encode_doc_id_block(doc_id_blk),
                            )?;
                            doc_id_blk.fill(0);

                            for (idx, &(_, ty)) in col_attrs.iter().enumerate() {
                                let b = std::mem::replace(
                                    &mut col_builders[idx],
                                    ColumnBlockBuilder::new(ty),
                                );
                                if !is_dict_col[idx] && b.present_count() > 0 {
                                    seg_col_blocks[idx].push((blk, b.encode()));
                                }
                            }

                            for (f_idx, &(aid, _)) in fts_attrs.iter().enumerate() {
                                let dl_blk = DocLenBlock::from_dls(&dl_arrs[f_idx][..row_cnt]);
                                if !dl_blk.is_empty() {
                                    doc_len_blocks.push((
                                        aid,
                                        RowBlock::new(seg, blk),
                                        dl_blk.encode(),
                                    ));
                                }
                                dl_arrs[f_idx].fill(0);
                            }
                            Ok(())
                        };

                    for (local_usize, ord) in (ord_start..ord_end).enumerate() {
                        let local = local_usize as LocalId;
                        let blk = local >> 8;
                        let slot = (local & 0xFF) as u8;
                        if cur_blk != blk {
                            flush_block(
                                cur_blk,
                                blk_row_count,
                                &mut doc_id_blk,
                                &mut col_builders,
                                &mut dl_arrs,
                                &mut seg_col_blocks,
                                &mut doc_ids_sink,
                                &mut accum.doc_len_blocks,
                            )?;
                            cur_blk = blk;
                            blk_row_count = 0;
                        }
                        blk_row_count += 1;

                        let staged_row = if need_staged_row {
                            u32::from_le_bytes(
                                rows_bytes[ord * 4..(ord + 1) * 4].try_into().unwrap(),
                            )
                        } else {
                            0
                        };
                        let doc_id = if let Some(dense_doc_ids) = dense_doc_ids {
                            read_doc_id_at(dense_doc_ids, ord as u32)
                        } else {
                            read_doc_id_at(doc_ids_mmap, staged_row)
                        };
                        let row_id = RowId::new(seg, local);

                        doc_id_blk[slot as usize] = doc_id;
                        if let Some(ref mut shard) = id_map_shard {
                            shard.push(KvItem {
                                key: doc_key(doc_id).to_vec(),
                                val: row_id.to_be_bytes().to_vec(),
                            })?;
                        }

                        let inline_bytes: &[u8] = if let Some(ref empty) = empty_schema_row {
                            empty.as_slice()
                        } else {
                            let staged_bytes =
                                read_doc_bytes(docs_idx_mmap, docs_shards, staged_row);
                            decode_staged_doc(staged_bytes)
                        };
                        rows_sink.put(&row_key(row_id), inline_bytes)?;

                        if let Some(ref mut sink) = vec_chunks_sink {
                            let vchunk = local / (VECTOR_CHUNK_SIZE as u32);
                            if vchunk != cur_vchunk {
                                if let Some(blob) = vec_chunk_builder.finish() {
                                    sink.put(&vector_chunk_key(seg, cur_vchunk), &blob)?;
                                }
                                cur_vchunk = vchunk;
                            }
                            let vbytes = if let Some(dense) = dense_vectors {
                                let off = ord * vec_byte_len;
                                &dense[off..off + vec_byte_len]
                            } else {
                                let off = (staged_row as usize) * vec_byte_len;
                                &vectors_mmap[off..off + vec_byte_len]
                            };
                            vec_chunk_builder.push_present_f32_bytes(vbytes);
                            if let (Some(rsink), Some((quantizer, ref_vec))) =
                                (rabitq_chunks_sink.as_mut(), rabitq_ctx)
                            {
                                let rchunk = local / (RABITQ_CHUNK_SIZE as u32);
                                if rchunk != cur_rchunk {
                                    if let Some(blob) = rabitq_chunk_builder.finish() {
                                        rsink.put(&rabitq_chunk_key(seg, cur_rchunk), &blob)?;
                                    }
                                    cur_rchunk = rchunk;
                                }
                                decode_f32_into(vbytes, &mut rabitq_vec_buf)?;
                                let (rn, vl, delta) = quantizer.encode_4bit_into(
                                    &rabitq_vec_buf,
                                    ref_vec,
                                    &mut rabitq_scratch,
                                    &mut rabitq_nibbles,
                                );
                                rabitq_chunk_builder.push_present(rn, vl, delta, &rabitq_nibbles);
                            }
                        }

                        let view = RowView::parse(inline_bytes)?;
                        if !bsi_specs.is_empty() {
                            let row_chunk = local / BSI_CHUNK_ROWS;
                            if row_chunk != bsi_chunk {
                                flush_bsi_chunk(
                                    &mut bsi_planes,
                                    bsi_chunk,
                                    &mut bsi_builders,
                                    &bsi_specs,
                                );
                                bsi_chunk = row_chunk;
                                bsi_builders.clear();
                                bsi_builders.resize_with(bsi_specs.len(), BsiChunkBuilder::new);
                            }
                            let in_chunk = local % BSI_CHUNK_ROWS;
                            for (idx, &(aid, _)) in bsi_specs.iter().enumerate() {
                                let value = view.get_scalar(aid)?;
                                if let Some(ordered) = ordered_value(&value) {
                                    bsi_builders[idx].insert(in_chunk, ordered);
                                }
                            }
                        }
                        if !col_attrs.is_empty() {
                            for i in 0..view.len() {
                                let (aid, _, _, _) = view.dir_entry(i);
                                if let Some(&pos) = col_attr_slot.get(&aid)
                                    && let Some(field) = view.get_raw_field(aid)?
                                {
                                    if is_dict_col[pos] {
                                        if field.is_null() {
                                            continue;
                                        }
                                        let chunk = blk >> 8;
                                        let need_new = dict_builders[pos]
                                            .as_ref()
                                            .is_none_or(|b| b.chunk() != chunk);
                                        if need_new {
                                            if let Some(mut old) = dict_builders[pos].take() {
                                                let finished = old.finish_chunk()?;
                                                for (b, bytes) in finished.blocks {
                                                    seg_col_blocks[pos].push((b, bytes));
                                                }
                                                if let Some((c, dbytes)) = finished.dict {
                                                    seg_col_dicts[pos].push((c, dbytes));
                                                }
                                                if let Some((c, fbytes)) = finished.fsst {
                                                    seg_col_fssts[pos].push((c, fbytes));
                                                }
                                            }
                                            let entry = schema.get_by_id(aid);
                                            dict_builders[pos] = Some(StringChunkColumnBuilder::new(
                                                chunk,
                                                entry.is_some_and(|e| e.dictionary),
                                                entry.is_some_and(|e| e.fsst),
                                            ));
                                        }
                                        dict_builders[pos]
                                            .as_mut()
                                            .unwrap()
                                            .push_row_field(blk, slot, field)?;
                                    } else {
                                        col_builders[pos].set_row_field(slot, field)?;
                                    }
                                }
                            }
                        }

                        if has_attr_index || !fts_attrs.is_empty() {
                            let entries = decode_row_entries(inline_bytes)?;
                            if has_attr_index {
                                for ak in extract_index_keys_from_entries(schema, &entries)? {
                                    let aid = u16::from_be_bytes([ak[0], ak[1]]);
                                    let tag = ak[2];
                                    if ak.len() > 3
                                        && tag != TAG_PRESENT
                                        && tag != TAG_BOOL
                                        && schema
                                            .get_by_id(aid)
                                            .is_some_and(|e| e.attr_type.is_ordered())
                                    {
                                        let z = seg_zones
                                            .entry((aid, tag))
                                            .or_insert_with(|| ZoneEntry::singleton(&ak[3..]));
                                        z.widen(&ak[3..]);
                                    }
                                    seg_inline_postings.entry(ak).or_default().insert(local);
                                }
                            }

                            if let Some(ref mut fs) = fts_shard {
                                for (aid, val) in &entries {
                                    let Some(&f_idx) = fts_attr_slot.get(aid) else {
                                        continue;
                                    };
                                    if matches!(val, AttributeValue::Null) {
                                        continue;
                                    }
                                    if let Some(analyzed) = fts_analyzers[f_idx]
                                        .analyze_attribute_value(val, &mut fts_buf)?
                                    {
                                        accum.fts_stats[f_idx].doc_count += 1;
                                        accum.fts_stats[f_idx].total_tokens +=
                                            analyzed.doc_len as u64;
                                        if analyzed.doc_len > 0 {
                                            dl_arrs[f_idx][slot as usize] = analyzed.doc_len;
                                            for (token, term) in analyzed.terms {
                                                fs.push(FtsPostingItem {
                                                    attr_id: *aid,
                                                    token,
                                                    seg,
                                                    blk,
                                                    slot,
                                                    tf: term.tf,
                                                    dl: analyzed.doc_len,
                                                    positions: term.positions,
                                                })?;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                    }

                    if let Some(ref mut sink) = vec_chunks_sink
                        && let Some(blob) = vec_chunk_builder.finish()
                    {
                        sink.put(&vector_chunk_key(seg, cur_vchunk), &blob)?;
                    }
                    if let Some(ref mut sink) = rabitq_chunks_sink
                        && let Some(blob) = rabitq_chunk_builder.finish()
                    {
                        sink.put(&rabitq_chunk_key(seg, cur_rchunk), &blob)?;
                    }

                    flush_block(
                        cur_blk,
                        blk_row_count,
                        &mut doc_id_blk,
                        &mut col_builders,
                        &mut dl_arrs,
                        &mut seg_col_blocks,
                        &mut doc_ids_sink,
                        &mut accum.doc_len_blocks,
                    )?;
                    for (pos, opt) in dict_builders.iter_mut().enumerate() {
                        if let Some(mut old) = opt.take() {
                            let finished = old.finish_chunk()?;
                            for (b, bytes) in finished.blocks {
                                seg_col_blocks[pos].push((b, bytes));
                            }
                            if let Some((c, dbytes)) = finished.dict {
                                seg_col_dicts[pos].push((c, dbytes));
                            }
                            if let Some((c, fbytes)) = finished.fsst {
                                seg_col_fssts[pos].push((c, fbytes));
                            }
                        }
                    }

                    flush_bsi_chunk(&mut bsi_planes, bsi_chunk, &mut bsi_builders, &bsi_specs);
                    if let Some(ref mut sink) = bsi_sink {
                        for ((aid, chunk, plane), bytes) in std::mem::take(&mut bsi_planes) {
                            sink.put(&bsi_key(seg, aid, chunk, plane), &bytes)?;
                        }
                    }

                    if let Some(ref mut sink) = cols_sink {
                        for (c_idx, &(aid, _)) in col_attrs.iter().enumerate() {
                            let blocks = &mut seg_col_blocks[c_idx];
                            blocks.sort_unstable_by_key(|(blk, _)| *blk);
                            for (blk, bytes) in blocks.iter() {
                                sink.put(&column_key(seg, aid, *blk), bytes)?;
                            }
                            let fssts = &mut seg_col_fssts[c_idx];
                            fssts.sort_unstable_by_key(|(chunk, _)| *chunk);
                            for (chunk, bytes) in fssts.iter() {
                                sink.put(&column_fsst_key(seg, aid, *chunk), bytes)?;
                            }
                            let dicts = &mut seg_col_dicts[c_idx];
                            dicts.sort_unstable_by_key(|(chunk, _)| *chunk);
                            for (chunk, bytes) in dicts.iter() {
                                sink.put(&column_dict_key(seg, aid, *chunk), bytes)?;
                            }
                        }
                    }

                    if let (Some(ps), Some(cs)) = (attr_p_shard.as_mut(), attr_c_shard.as_mut()) {
                        for (ak, bm) in seg_inline_postings {
                            let cnt = bm.len();
                            ps.push(KvItem {
                                key: make_posting_key(&ak, seg),
                                val: SegPosting::from_bitmap(bm).encode()?,
                            })?;
                            cs.push(CountDeltaItem {
                                key: ak,
                                count: cnt,
                            })?;
                        }
                    }

                    for ((aid, tag), z) in seg_zones {
                        accum.zones.push((seg, aid, tag, z));
                    }

                    accum.seg_metas.push((
                        seg,
                        SegmentMeta {
                            state: SegmentState::Sealed,
                            flags: seg_flags,
                            row_count: seg_rows as u32,
                            deleted_count: 0,
                            forward_target: 0,
                            forward_base: 0,
                            forwarded_at_epoch: 0,
                            created_seq: 1,
                            sealed_seq: 1,
                        },
                    ));
                }

                if let Some(s) = attr_p_shard {
                    s.finish()?;
                }
                if let Some(s) = attr_c_shard {
                    s.finish()?;
                }
                if let Some(s) = fts_shard {
                    s.finish()?;
                }

                if let Some(shard) = id_map_shard {
                    shard.finish()?;
                }
                accum.rows_ssts = rows_sink.finish()?;
                if let Some(sink) = vec_chunks_sink {
                    accum.vec_chunks_ssts = sink.finish()?;
                }
                if let Some(sink) = rabitq_chunks_sink {
                    accum.rabitq_chunks_ssts = sink.finish()?;
                }
                accum.doc_ids_ssts = doc_ids_sink.finish()?;
                if let Some(sink) = cols_sink {
                    accum.cols_ssts = sink.finish()?;
                }
                if let Some(sink) = bsi_sink {
                    accum.bsi_ssts = sink.finish()?;
                }
                Ok(accum)
            })
            .collect::<Result<Vec<_>>>()
    })?;

    let mut cf_files: BTreeMap<String, Vec<SstFileInfo>> = BTreeMap::new();
    let mut seg_metas = Vec::with_capacity(num_segs as usize);
    let mut zones = Vec::new();
    let mut doc_len_blocks = Vec::new();
    let mut merged_fts_stats: BTreeMap<AttrId, AttrFtsStats> = BTreeMap::new();
    let mut slabs_doc_ids_ssts: Vec<SstFileInfo> = Vec::new();
    let mut slabs_vec_chunks_ssts: Vec<SstFileInfo> = Vec::new();
    let mut slabs_rabitq_ssts: Vec<SstFileInfo> = Vec::new();
    let mut records_rows_ssts: Vec<SstFileInfo> = Vec::new();
    let mut records_bsi_ssts: Vec<SstFileInfo> = Vec::new();
    let mut cols_ssts: Vec<SstFileInfo> = Vec::new();

    for w in worker_results {
        records_rows_ssts.extend(w.rows_ssts);
        slabs_doc_ids_ssts.extend(w.doc_ids_ssts);
        slabs_vec_chunks_ssts.extend(w.vec_chunks_ssts);
        slabs_rabitq_ssts.extend(w.rabitq_chunks_ssts);
        cols_ssts.extend(w.cols_ssts);
        records_bsi_ssts.extend(w.bsi_ssts);
        seg_metas.extend(w.seg_metas);
        zones.extend(w.zones);
        doc_len_blocks.extend(w.doc_len_blocks);
        for (i, st) in w.fts_stats.into_iter().enumerate() {
            let entry = merged_fts_stats.entry(fts_attrs[i].0).or_default();
            entry.doc_count += st.doc_count;
            entry.total_tokens += st.total_tokens;
        }
    }
    if !cols_ssts.is_empty() {
        cf_files.insert(CF_COLUMNS.to_owned(), cols_ssts);
    }

    let mut default_id_map_files: Vec<SstFileInfo> = Vec::new();
    if let Some(sorter) = id_map_sorter {
        default_id_map_files = emit_sorted_kv_sst(
            bundle_dir,
            DEFAULT_CF_NAME,
            "default/id-map-part-00",
            target_sst_bytes,
            sorter,
        )?;
    }

    let mut postings_attr_files: Vec<SstFileInfo> = Vec::new();
    if let Some(sorter) = attr_postings_sorter {
        postings_attr_files = emit_sorted_kv_sst(
            bundle_dir,
            CF_POSTINGS,
            "cf_postings/attr-part-00",
            target_sst_bytes,
            sorter,
        )?;
    }
    let attr_count_deltas = if let Some(sorter) = attr_counts_sorter {
        collect_summed_counts(sorter)?
    } else {
        Vec::new()
    };

    let mut postings_skip_files: Vec<SstFileInfo> = Vec::new();
    let mut records_pos_files: Vec<SstFileInfo> = Vec::new();
    let mut default_terms_files: Vec<SstFileInfo> = Vec::new();
    let (new_fts_terms, updated_fts_terms, next_fts_term_id) = if let Some(sorter) = fts_sorter {
        let attr_lookup: HashMap<AttrId, bool> = fts_attrs
            .iter()
            .map(|&(id, cfg)| (id, cfg.index_positions))
            .collect();
        let mut iter = sorter.into_sorted_iter()?;

        if is_append_mode {
            let skips_sorter = ExternalSorter::<KvItem>::new(
                "fts_skips_append",
                stage_dir.join("runs_fts_skips"),
                memory_budget_bytes / 4,
                1,
            )?;
            let positions_sorter = ExternalSorter::<KvItem>::new(
                "fts_positions_append",
                stage_dir.join("runs_fts_positions"),
                memory_budget_bytes / 4,
                1,
            )?;
            let mut skips_shard = skips_sorter.shard();
            let mut positions_shard = positions_sorter.shard();
            let mut new_terms = Vec::new();
            let mut upd_terms = Vec::new();

            let next_tid = emit_fts_streams_inner(
                &mut iter,
                &attr_lookup,
                existing_fts_terms,
                fts_next_term_id_init,
                is_append_mode,
                &mut |k, v| {
                    new_terms.push((k.to_vec(), v.to_vec()));
                    Ok(())
                },
                &mut |d| {
                    upd_terms.push(d);
                    Ok(())
                },
                &mut |k, v| {
                    skips_shard.push(KvItem {
                        key: k.to_vec(),
                        val: v.to_vec(),
                    })
                },
                &mut |k, v| {
                    positions_shard.push(KvItem {
                        key: k.to_vec(),
                        val: v.to_vec(),
                    })
                },
            )?;
            skips_shard.finish()?;
            positions_shard.finish()?;

            postings_skip_files = emit_sorted_kv_sst(
                bundle_dir,
                CF_POSTINGS,
                "cf_postings/fts-skips-part-00",
                target_sst_bytes,
                skips_sorter,
            )?;
            records_pos_files = emit_sorted_kv_sst(
                bundle_dir,
                CF_RECORDS,
                "cf_records/fts-pos-part-00",
                target_sst_bytes,
                positions_sorter,
            )?;
            (new_terms, upd_terms, next_tid)
        } else {
            let terms_opts = cf_options_for(DEFAULT_CF_NAME, &block_cache)?;
            let skips_opts = cf_options_for(CF_POSTINGS, &block_cache)?;
            let positions_opts = cf_options_for(CF_RECORDS, &block_cache)?;

            let mut terms_sink = SstSink::new(
                bundle_dir.to_path_buf(),
                DEFAULT_CF_NAME,
                &terms_opts,
                target_sst_bytes,
                "default/fts-terms-part-00",
            );
            let mut skips_sink = SstSink::new(
                bundle_dir.to_path_buf(),
                CF_POSTINGS,
                &skips_opts,
                target_sst_bytes,
                "cf_postings/fts-skips-part-00",
            );
            let mut positions_sink = SstSink::new(
                bundle_dir.to_path_buf(),
                CF_RECORDS,
                &positions_opts,
                target_sst_bytes,
                "cf_records/fts-pos-part-00",
            );

            let next_tid = emit_fts_streams_inner(
                &mut iter,
                &attr_lookup,
                existing_fts_terms,
                fts_next_term_id_init,
                false,
                &mut |k, v| terms_sink.put(k, v),
                &mut |_| Ok(()),
                &mut |k, v| skips_sink.put(k, v),
                &mut |k, v| positions_sink.put(k, v),
            )?;

            default_terms_files = terms_sink.finish()?;
            postings_skip_files = skips_sink.finish()?;
            records_pos_files = positions_sink.finish()?;
            (Vec::new(), Vec::new(), next_tid)
        }
    } else {
        (Vec::new(), Vec::new(), fts_next_term_id_init)
    };

    // Assemble each shared CF in strictly ascending leading-tag order.
    let mut slabs_files = slabs_doc_ids_ssts; // 0x01
    slabs_files.extend(slabs_vec_chunks_ssts); // 0x02
    slabs_files.extend(slabs_rabitq_ssts); // 0x04
    if !slabs_files.is_empty() {
        cf_files.insert(CF_SLABS.to_owned(), slabs_files);
    }

    let mut records_files = records_rows_ssts; // 0x01
    records_files.extend(records_bsi_ssts); // 0x02
    records_files.extend(records_pos_files); // 0x03
    if !records_files.is_empty() {
        cf_files.insert(CF_RECORDS.to_owned(), records_files);
    }

    let mut postings_files = postings_attr_files; // 0x01
    postings_files.extend(postings_skip_files); // 0x02
    if !postings_files.is_empty() {
        cf_files.insert(CF_POSTINGS.to_owned(), postings_files);
    }

    let mut default_files = default_id_map_files; // 0x20
    default_files.extend(default_terms_files); // 0x21
    if !default_files.is_empty() {
        cf_files.insert(DEFAULT_CF_NAME.to_owned(), default_files);
    }

    Ok(SegmentPassOutputs {
        cf_files,
        seg_metas,
        zones,
        doc_len_blocks,
        attr_count_deltas,
        fts_attr_stats: merged_fts_stats,
        new_fts_terms,
        updated_fts_terms,
        next_fts_term_id,
    })
}

/// Encode the current bit-slice chunk into deterministic `(attr, chunk, plane)` keys.
fn flush_bsi_chunk(
    planes: &mut BTreeMap<(AttrId, u32, u8), Vec<u8>>,
    chunk: u32,
    builders: &mut [BsiChunkBuilder],
    specs: &[(AttrId, AttributeType)],
) {
    if chunk == u32::MAX {
        return;
    }
    for (&(attr_id, _), builder) in specs.iter().zip(builders.iter_mut()) {
        for (plane, bytes) in builder.encode_planes() {
            planes.insert((attr_id, chunk, plane), bytes);
        }
        *builder = BsiChunkBuilder::new();
    }
}
