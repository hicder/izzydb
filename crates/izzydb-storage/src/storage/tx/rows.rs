//! Rows, vectors, id map, and row-to-doc block map overlay.

use izzydb_core::config::{
    AttrId, DistanceMetric, DocId, RABITQ_CHUNK_SIZE, ROW_BLOCK_SIZE, RowId, SegmentId,
    VECTOR_CHUNK_SIZE,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_rabitq::{EncodeScratch, RabitqQuantizer};

use crate::codec::{SEG_FLAG_HAS_VECTORS, SegmentState, column_key};
use crate::node::{decode_f32_into, decode_f32_slice};
use crate::rabitq_chunks::RabitqChunkBuilder;
use crate::vector_chunks::{VectorChunkBuilder, VectorChunkView};


use super::*;

impl <'a> TxContext<'a> {
    // -----------------------------------------------------------------------
    // Rows, vectors, id map, and row->doc block map
    // -----------------------------------------------------------------------

    pub fn get_id_map(&self, doc_id: DocId) -> Result<Option<RowId>> {
        if let Some(opt) = self.dirty_id_map.get(&doc_id) {
            return Ok(*opt);
        }
        self.storage.get_id_map(doc_id)
    }

    pub fn put_id_map(&mut self, doc_id: DocId, row: RowId) {
        self.dirty_id_map.insert(doc_id, Some(row));
    }

    pub fn delete_id_map(&mut self, doc_id: DocId) {
        self.dirty_id_map.insert(doc_id, None);
    }

    pub fn get_row_bytes(&self, row: RowId) -> Result<Option<Vec<u8>>> {
        let base = match self.dirty_rows.get(&row) {
            Some(opt) => opt.clone(),
            None => self.storage.get_row_bytes(row)?,
        };
        match self.row_patch_operand(row) {
            None => Ok(base),
            Some(operand) => {
                let operand = operand?;
                Ok(Some(crate::codec::apply_row_patch(base.as_deref(), &operand)?))
            }
        }
    }

    pub fn put_row_bytes(&mut self, row: RowId, bytes: Vec<u8>) {
        self.dirty_rows.insert(row, Some(bytes));
    }

    pub fn delete_row(&mut self, row: RowId) {
        self.dirty_rows.insert(row, None);
    }

    pub fn put_column_block(
        &mut self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
        bytes: Vec<u8>,
    ) {
        let key = column_key(seg, attr_id, block);
        self.dirty_column_patches.remove(&key);
        self.dirty_columns.insert(key, bytes);
    }

    /// Visit every live (non-tombstoned, non-deleted) row in `seg` in ascending `RowId` order,
    /// overlaying uncommitted `dirty_rows` and `dirty_seg_deletes` inside this transaction.
    pub fn visit_segment_live_rows_in_tx(
        &self,
        seg: SegmentId,
        mut visit: impl FnMut(RowId, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let mut last_db_row: Option<RowId> = None;
        let snap = self.storage.segments.snapshot();
        let deleted_bm = self
            .dirty_seg_deletes
            .get(&seg)
            .or_else(|| snap.get(seg).and_then(|e| e.deleted.as_deref()));

        self.storage.visit_segment_rows(seg, |row, db_bytes| {
            last_db_row = Some(row);
            if deleted_bm.is_some_and(|bm| bm.contains(row.local())) {
                return Ok(());
            }
            // Overlay any staged row patch on whichever base wins (staged put
            // or committed bytes), mirroring `get_row_bytes`.
            match self.dirty_rows.get(&row) {
                Some(Some(bytes)) => match self.row_patch_operand(row) {
                    Some(operand) => {
                        let operand = operand?;
                        let merged =
                            crate::codec::apply_row_patch(Some(bytes), &operand)?;
                        visit(row, &merged)
                    }
                    None => visit(row, bytes),
                },
                Some(None) => Ok(()),
                None => match self.row_patch_operand(row) {
                    Some(operand) => {
                        let operand = operand?;
                        let merged =
                            crate::codec::apply_row_patch(Some(db_bytes), &operand)?;
                        visit(row, &merged)
                    }
                    None => visit(row, db_bytes),
                },
            }
        })?;

        let start_dirty = match last_db_row {
            Some(r) => RowId::new(seg, r.local().saturating_add(1)),
            None => RowId::new(seg, 0),
        };
        let end_dirty = RowId::new(seg, u32::MAX);
        for (&row, opt) in self.dirty_rows.range(start_dirty..=end_dirty) {
            if deleted_bm.is_some_and(|bm| bm.contains(row.local())) {
                continue;
            }
            if let Some(bytes) = opt {
                match self.row_patch_operand(row) {
                    Some(operand) => {
                        let operand = operand?;
                        let merged =
                            crate::codec::apply_row_patch(Some(bytes), &operand)?;
                        visit(row, &merged)?;
                    }
                    None => visit(row, bytes)?,
                }
            }
        }
        Ok(())
    }

    pub fn set_row_doc_id(&mut self, row: RowId, doc_id: DocId) -> Result<()> {
        let key = (row.seg(), row.block_idx());
        if !self.dirty_doc_id_blocks.contains_key(&key) {
            let block = match self.storage.get_doc_id_block(key.0, key.1)? {
                Some(arc) => Box::new(*arc),
                None => Box::new([0u64; ROW_BLOCK_SIZE]),
            };
            self.dirty_doc_id_blocks.insert(key, block);
        }
        self.dirty_doc_id_blocks.get_mut(&key).unwrap()[row.slot() as usize] = doc_id;
        Ok(())
    }

    pub fn put_vector(&mut self, row: RowId, vec: Vec<f32>) {
        debug_assert_eq!(vec.len(), self.storage.dim);
        self.dirty_vectors.insert(row, Some(vec));
    }

    pub fn delete_vector(&mut self, row: RowId) {
        self.dirty_vectors.insert(row, None);
    }

    pub fn get_vector(&self, row: RowId) -> Result<Option<Vec<f32>>> {
        if let Some(opt) = self.dirty_vectors.get(&row) {
            return Ok(opt.clone());
        }
        if self.sealed_vector_chunk_segs.contains(&row.seg()) {
            let Some(blob) = self
                .dirty_vector_chunks
                .get(&(row.seg(), row.vector_chunk_idx()))
            else {
                return Ok(None);
            };
            let view = VectorChunkView::parse(blob, self.storage.dim)?;
            let Some(vbytes) = view.vector_bytes(row.vector_chunk_slot()) else {
                return Ok(None);
            };
            return Ok(Some(decode_f32_slice(vbytes, self.storage.dim)?));
        }
        self.storage.get_vector(row)
    }

    /// Pack all live vectors in newly sealed `seg` into `cf_vector_chunks` blobs inside this
    /// transaction and drop per-row `cf_vectors` entries for `seg`.
    pub fn build_segment_vector_chunks(&mut self, seg: SegmentId) -> Result<usize> {
        let meta = self.get_seg_meta(seg).ok_or_else(|| {
            TreeError::CorruptedData(format!(
                "build_segment_vector_chunks: missing SegmentMeta for {seg}"
            ))
        })?;
        if meta.state != SegmentState::Sealed {
            return Err(TreeError::InvariantViolation(format!(
                "cannot build vector chunks for non-sealed segment {seg} ({:?})",
                meta.state
            )));
        }
        if self.sealed_vector_chunk_segs.contains(&seg) {
            return Ok(0);
        }
        let dim = self.storage.dim;
        if dim == 0 || (meta.flags & SEG_FLAG_HAS_VECTORS) == 0 || meta.row_count == 0 {
            self.sealed_vector_chunk_segs.insert(seg);
            return Ok(0);
        }

        let expected_bytes = dim * 4;
        let window_rows = (64 * VECTOR_CHUNK_SIZE) as u32;
        let mut chunks_written = 0usize;
        let mut builder = VectorChunkBuilder::new(dim);
        let mut win_start = 0u32;

        while win_start < meta.row_count {
            let win_end = win_start.saturating_add(window_rows).min(meta.row_count);
            let mut to_fetch = Vec::new();
            for local in win_start..win_end {
                let row = RowId::new(seg, local);
                if !self.dirty_vectors.contains_key(&row) {
                    to_fetch.push(row);
                }
            }

            let fetched = self.storage.multi_get_vectors_pinned(&to_fetch)?;
            let mut fetch_idx = 0usize;

            for local in win_start..win_end {
                let row = RowId::new(seg, local);
                if let Some(opt_vec) = self.dirty_vectors.get(&row) {
                    match opt_vec {
                        Some(vec) => builder.push_present(vec),
                        None => builder.push_absent(),
                    }
                } else {
                    let opt_slice = fetched[fetch_idx].as_deref();
                    fetch_idx += 1;
                    match opt_slice {
                        Some(bytes) => {
                            if bytes.len() != expected_bytes {
                                return Err(TreeError::CorruptedData(format!(
                                    "vector {row:?} expected {expected_bytes} bytes, got {}",
                                    bytes.len()
                                )));
                            }
                            builder.push_present_bytes(bytes);
                        }
                        None => builder.push_absent(),
                    }
                }

                if builder.len() == VECTOR_CHUNK_SIZE || local + 1 == win_end {
                    let chunk_idx = local / (VECTOR_CHUNK_SIZE as u32);
                    if let Some(blob) = builder.finish() {
                        self.dirty_vector_chunks.insert((seg, chunk_idx), blob);
                        chunks_written += 1;
                    }
                }
            }
            win_start = win_end;
        }

        let seg_keys: Vec<RowId> = self
            .dirty_vectors
            .range(RowId::new(seg, 0)..=RowId::new(seg, u32::MAX))
            .map(|(&r, _)| r)
            .collect();
        for r in seg_keys {
            self.dirty_vectors.remove(&r);
        }
        self.sealed_vector_chunk_segs.insert(seg);
        Ok(chunks_written)
    }

    /// Stage one raw `cf_rabitq_codes` chunk blob for `(seg, chunk)` inside this transaction.
    pub fn put_rabitq_chunk(&mut self, seg: SegmentId, chunk: u32, bytes: Vec<u8>) {
        self.dirty_rabitq_chunks.insert((seg, chunk), bytes);
    }

    /// Encode all vector slots of newly sealed `seg` against the collection's global routing
    /// reference centroid and stage them into `cf_rabitq_codes`.
    ///
    /// Expects [`TxContext::build_segment_vector_chunks`] to have already run for `seg`. If
    /// `metric != DotProduct` and `routing_ref` has not been initialized yet, initializes
    /// `routing_ref` to the mean of `seg`'s vectors.
    pub fn build_segment_rabitq_codes(
        &mut self,
        seg: SegmentId,
        quantizer: &RabitqQuantizer,
        metric: DistanceMetric,
    ) -> Result<usize> {
        let meta = self.get_seg_meta(seg).ok_or_else(|| {
            TreeError::CorruptedData(format!(
                "build_segment_rabitq_codes: missing SegmentMeta for {seg}"
            ))
        })?;
        if meta.state != SegmentState::Sealed {
            return Err(TreeError::InvariantViolation(format!(
                "cannot build rabitq codes for non-sealed segment {seg} ({:?})",
                meta.state
            )));
        }
        let dim = self.storage.dim;
        if dim == 0 || (meta.flags & SEG_FLAG_HAS_VECTORS) == 0 || meta.row_count == 0 {
            return Ok(0);
        }

        let words = quantizer.num_words();
        let ref_vec: Vec<f32> = if metric == DistanceMetric::DotProduct {
            vec![0.0f32; dim]
        } else if let Some(existing) = self.routing_ref() {
            existing.to_vec()
        } else {
            let mut mean = vec![0.0f64; dim];
            let mut count = 0u64;
            let mut tmp = vec![0.0f32; dim];
            let num_vchunks = meta.row_count.div_ceil(VECTOR_CHUNK_SIZE as u32);
            for vc in 0..num_vchunks {
                let Some(blob) = self.dirty_vector_chunks.get(&(seg, vc)) else {
                    continue;
                };
                let view = VectorChunkView::parse(blob, dim)?;
                for s in 0..view.chunk_len() {
                    if let Some(vb) = view.vector_bytes(s) {
                        decode_f32_into(vb, &mut tmp)?;
                        for (acc, &v) in mean.iter_mut().zip(tmp.iter()) {
                            *acc += v as f64;
                        }
                        count += 1;
                    }
                }
            }
            if count == 0 {
                return Ok(0);
            }
            let inv = 1.0 / (count as f64);
            let mean_f32: Vec<f32> = mean.into_iter().map(|s| (s * inv) as f32).collect();
            self.set_routing_ref(mean_f32.clone());
            mean_f32
        };

        let mut chunks_written = 0usize;
        let mut builder = RabitqChunkBuilder::new(words);
        let mut scratch = EncodeScratch::default();
        let mut nibbles = vec![0u8; quantizer.padded_dim() / 2];
        let mut vec_buf = vec![0.0f32; dim];
        let rchunk_rows = RABITQ_CHUNK_SIZE as u32;
        let vchunk_rows = VECTOR_CHUNK_SIZE as u32;
        let num_rchunks = meta.row_count.div_ceil(rchunk_rows);

        for rchunk in 0..num_rchunks {
            let start = rchunk * rchunk_rows;
            let end = (start + rchunk_rows).min(meta.row_count);
            let mut cur_vc = u32::MAX;
            let mut cur_view: Option<VectorChunkView<'_>> = None;

            for local in start..end {
                let vc = local / vchunk_rows;
                if vc != cur_vc {
                    cur_vc = vc;
                    cur_view = match self.dirty_vector_chunks.get(&(seg, vc)) {
                        Some(blob) => Some(VectorChunkView::parse(blob, dim)?),
                        None => None,
                    };
                }
                let vslot = (local % vchunk_rows) as usize;
                if let Some(vb) = cur_view.and_then(|v| v.vector_bytes(vslot)) {
                    decode_f32_into(vb, &mut vec_buf)?;
                    let (res_norm_sq, vl, delta) = quantizer.encode_4bit_into(
                        &vec_buf,
                        &ref_vec,
                        &mut scratch,
                        &mut nibbles,
                    );
                    builder.push_present(res_norm_sq, vl, delta, &nibbles);
                } else {
                    builder.push_absent();
                }
            }
            if let Some(blob) = builder.finish() {
                self.dirty_rabitq_chunks.insert((seg, rchunk), blob);
                chunks_written += 1;
            }
        }
        Ok(chunks_written)
    }

    /// Fetch full-precision vectors for `rows` into a flat `rows.len() * dim` buffer,
    /// honoring read-your-own-writes mutations in `dirty_vectors` and `dirty_vector_chunks`.
    pub fn get_vectors_flat(&self, rows: &[RowId]) -> Result<Vec<f32>> {
        let dim = self.storage.dim;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; rows.len() * dim];
        let mut missing: Vec<(RowId, usize)> = Vec::new();
        for (slot, &row) in rows.iter().enumerate() {
            match self.dirty_vectors.get(&row) {
                Some(Some(vec)) => {
                    out[slot * dim..(slot + 1) * dim].copy_from_slice(vec);
                }
                Some(None) => {
                    return Err(TreeError::CorruptedData(format!(
                        "vector {row:?} was deleted in tx"
                    )));
                }
                None if self.sealed_vector_chunk_segs.contains(&row.seg()) => {
                    let blob = self
                        .dirty_vector_chunks
                        .get(&(row.seg(), row.vector_chunk_idx()))
                        .ok_or_else(|| {
                            TreeError::CorruptedData(format!(
                                "missing vector chunk for sealed {row:?} in tx"
                            ))
                        })?;
                    let view = VectorChunkView::parse(blob, dim)?;
                    let vbytes = view.vector_bytes(row.vector_chunk_slot()).ok_or_else(|| {
                        TreeError::CorruptedData(format!(
                            "missing vector {row:?} in sealed tx chunk"
                        ))
                    })?;
                    decode_f32_into(vbytes, &mut out[slot * dim..(slot + 1) * dim])?;
                }
                None => missing.push((row, slot)),
            }
        }
        if !missing.is_empty() {
            missing.sort_unstable_by_key(|&(row, _)| row);
            let sorted_ids: Vec<RowId> = missing.iter().map(|&(row, _)| row).collect();
            let expected_bytes = dim * 4;
            self.storage.visit_vectors_pinned(&sorted_ids, |idx, opt_slice| {
                let (row, slot) = missing[idx];
                let slice = opt_slice.ok_or_else(|| {
                    TreeError::CorruptedData(format!("missing vector {row:?} in vector storage"))
                })?;
                if slice.len() != expected_bytes {
                    return Err(TreeError::CorruptedData(format!(
                        "vector {row:?} expected {expected_bytes} bytes, got {}",
                        slice.len()
                    )));
                }
                decode_f32_into(slice, &mut out[slot * dim..(slot + 1) * dim])
            })?;
        }
        Ok(out)
    }
}
