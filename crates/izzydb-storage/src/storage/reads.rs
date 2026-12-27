//! Point reads: manifest, schema, id map, rows, columns, vectors, doc ids, nodes.

use std::collections::BTreeMap;
use std::sync::Arc;

use rocksdb::{
    DBPinnableSlice,
    IteratorMode, PrefixRange, ReadOptions,
};

use izzydb_core::config::{
    AttrId, DocId, NodeId, ROW_BLOCK_SIZE, RowId, SegmentId, VectorStorageDtype,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::CollectionSchema;

use crate::codec::{
    ID_MAP_TAG, INTERNAL_NODE_TAG, Manifest, REC_BSI_TAG, SEG_DELETES_TAG, SEG_META_TAG,
    SLAB_RABITQ_CODES_TAG, SegmentMeta, column_key, decode_doc_id_block, decode_id_map_key,
    decode_rabitq_chunk_key, decode_roaring_bitmap, doc_id_block_key, open_vector_key,
    rabitq_chunk_key, row_key, vector_chunk_key,
};
use crate::leaf_attrs::{LeafAttrSpec, NodeSummary};
use crate::node::{AnnMeta, PackedInternalNode, PackedLeafNode, decode_f32_slice};
use crate::rabitq_chunks::{RabitqChunkView, rabitq_slot_stride};
use crate::vector_chunks::{VectorBytes, VectorChunkView};


use super::*;

/// Overflow blobs returned by `Storage::ensure_rabitq_segments_cached` when cache budget is full.
type RabitqOverflowMap = std::collections::HashMap<SegmentId, Arc<[u8]>>;

impl Storage {
    /// Read options for batched point reads on the search hot path.
    ///
    /// Enables RocksDB `async_io` (io_uring-backed overlapping reads) when the `io-uring`
    /// feature is compiled in, so concurrent leaf/rerank `MultiGet` batches issue in parallel
    /// in kernel space instead of serializing `pread()` calls. No-op otherwise.
    pub fn async_read_options(&self) -> ReadOptions {
        #[allow(unused_mut)]
        let mut ro = ReadOptions::default();
        #[cfg(feature = "io-uring")]
        ro.set_async_io(true);
        ro
    }

    /// Take a point-in-time RocksDB snapshot and read `(Manifest, SegmentTableSnapshot, id_map)`
    /// at that exact snapshot.
    #[allow(clippy::type_complexity)]
    pub fn snapshot_id_map_and_state(
        &self,
    ) -> Result<(Manifest, SegmentTableSnapshot, Vec<(DocId, RowId)>)> {
        let snap = self.db.snapshot();
        let mut ro_def = ReadOptions::default();
        ro_def.set_snapshot(&snap);

        let manifest_bytes = self
            .db
            .get_opt(MANIFEST_KEY, &ro_def)
            .map_err(map_db_err)?
            .ok_or_else(|| TreeError::CorruptedData("missing manifest in snapshot".into()))?;
        let manifest = Manifest::decode(&manifest_bytes)?;

        let mut entries: BTreeMap<SegmentId, SegmentEntry> = BTreeMap::new();
        {
            let mut ro = ReadOptions::default();
            ro.set_snapshot(&snap);
            ro.set_iterate_range(PrefixRange(&[SEG_META_TAG][..]));
            let mut it = self.db.raw_iterator_opt(ro);
            it.seek([SEG_META_TAG]);
            while let Some((k, v)) = it.item() {
                let seg = decode_u32_key(&k[1..])?;
                entries.insert(
                    seg,
                    SegmentEntry {
                        meta: SegmentMeta::decode(v)?,
                        deleted: None,
                    },
                );
                it.next();
            }
            it.status().map_err(map_db_err)?;
        }
        {
            let mut ro = ReadOptions::default();
            ro.set_snapshot(&snap);
            ro.set_iterate_range(PrefixRange(&[SEG_DELETES_TAG][..]));
            let mut it = self.db.raw_iterator_opt(ro);
            it.seek([SEG_DELETES_TAG]);
            while let Some((k, v)) = it.item() {
                let seg = decode_u32_key(&k[1..])?;
                let bm = decode_roaring_bitmap(v)?;
                if let Some(entry) = entries.get_mut(&seg) {
                    entry.deleted = (!bm.is_empty()).then(|| Arc::new(bm));
                }
                it.next();
            }
            it.status().map_err(map_db_err)?;
        }
        let seg_snap = SegmentTableSnapshot::from_entries(entries);

        let mut id_map = Vec::with_capacity(manifest.live_rows as usize);
        {
            let mut ro = ReadOptions::default();
            ro.set_snapshot(&snap);
            ro.set_iterate_range(PrefixRange(&[ID_MAP_TAG][..]));
            let mut it = self.db.raw_iterator_opt(ro);
            it.seek([ID_MAP_TAG]);
            while let Some((k, v)) = it.item() {
                let doc_id = decode_id_map_key(k)?;
                let r_arr: [u8; 8] = v.as_ref().try_into().map_err(|_| {
                    TreeError::CorruptedData(
                        "default 0x20 id_map value expected 8 bytes".into(),
                    )
                })?;
                id_map.push((doc_id, RowId::from_be_bytes(r_arr)));
                it.next();
            }
            it.status().map_err(map_db_err)?;
        }
        Ok((manifest, seg_snap, id_map))
    }

    pub fn get_manifest(&self) -> Result<Option<Manifest>> {
        match self.db.get_pinned(MANIFEST_KEY).map_err(map_db_err)? {
            Some(bytes) => Ok(Some(Manifest::decode(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_ann_meta(&self) -> Result<Option<AnnMeta>> {
        match self.db.get_pinned(ANN_META_KEY).map_err(map_db_err)? {
            Some(bytes) => Ok(Some(AnnMeta::decode(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_schema(&self) -> Result<Option<CollectionSchema>> {
        match self.db.get(SCHEMA_KEY).map_err(map_db_err)? {
            Some(bytes) => Ok(Some(CollectionSchema::decode(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn put_schema(&self, schema: &CollectionSchema) -> Result<()> {
        let mut batch = self.new_batch();
        batch.put_schema(schema);
        self.write_batch(batch)
    }

    pub fn get_id_map(&self, doc_id: DocId) -> Result<Option<RowId>> {
        match self.db.get_pinned(doc_key(doc_id)).map_err(map_db_err)? {
            Some(bytes) => {
                let arr: [u8; 8] = bytes.as_ref().try_into().map_err(|_| {
                    TreeError::CorruptedData(format!(
                        "default 0x20 id_map value expected 8 bytes, got {}",
                        bytes.len()
                    ))
                })?;
                Ok(Some(RowId::from_be_bytes(arr)))
            }
            None => Ok(None),
        }
    }

    pub fn multi_get_id_map(&self, doc_ids: &[DocId]) -> Result<Vec<Option<RowId>>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(DEFAULT_CF_NAME)?;
        let keys: Vec<[u8; 9]> = doc_ids.iter().map(|&id| doc_key(id)).collect();
        let sorted = doc_ids.windows(2).all(|w| w[0] <= w[1]);
        let results = self.db.batched_multi_get_cf(cf, keys.iter(), sorted);
        let mut out = Vec::with_capacity(doc_ids.len());
        for res in results {
            match res.map_err(map_db_err)? {
                Some(slice) => {
                    let arr: [u8; 8] = slice.as_ref().try_into().map_err(|_| {
                        TreeError::CorruptedData(format!(
                            "default 0x20 id_map value expected 8 bytes, got {}",
                            slice.len()
                        ))
                    })?;
                    out.push(Some(RowId::from_be_bytes(arr)));
                }
                None => out.push(None),
            }
        }
        Ok(out)
    }

    pub fn get_row_bytes(&self, row: RowId) -> Result<Option<Vec<u8>>> {
        let cf = self.cf(CF_RECORDS)?;
        self.db.get_cf(cf, row_key(row)).map_err(map_db_err)
    }

    pub fn get_row_bytes_pinned(&self, row: RowId) -> Result<Option<DBPinnableSlice<'_>>> {
        let cf = self.cf(CF_RECORDS)?;
        self.db.get_pinned_cf(cf, row_key(row)).map_err(map_db_err)
    }

    pub fn multi_get_row_bytes_pinned(
        &self,
        sorted_rows: &[RowId],
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        self.batched_multi_get_row_pinned(CF_RECORDS, sorted_rows, true)
    }

    pub fn get_column_block_pinned(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        block: u32,
    ) -> Result<Option<DBPinnableSlice<'_>>> {
        let cf = self.cf(CF_COLUMNS)?;
        self.db
            .get_pinned_cf(cf, column_key(seg, attr_id, block))
            .map_err(map_db_err)
    }

    /// Whether any committed `cf_columns` data block exists for `(seg, attr_id, chunk)`.
    pub fn column_chunk_has_blocks(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<bool> {
        let block_span = crate::codec::COLUMN_DICT_CHUNK_BLOCKS;
        let start_block = chunk.saturating_mul(block_span);
        let end_block = chunk.saturating_add(1).saturating_mul(block_span);
        let start = column_key(seg, attr_id, start_block);
        let end = column_key(seg, attr_id, end_block);
        let cf = self.cf(CF_COLUMNS)?;
        let mut iter = self.db.iterator_cf(
            cf,
            IteratorMode::From(&start, rocksdb::Direction::Forward),
        );
        if let Some(item) = iter.next() {
            let (key, _) = item.map_err(map_db_err)?;
            return Ok(key.as_ref() < &end[..]);
        }
        Ok(false)
    }

    /// Batch pinned `multi_get` against `cf_columns` for `(seg, attr_id, block)` keys.
    /// When `sorted_input` is true, `keys` must be in ascending `(seg, attr_id, block)` order.
    pub fn multi_get_column_blocks_pinned(
        &self,
        keys: &[(SegmentId, AttrId, u32)],
        sorted_input: bool,
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_COLUMNS)?;
        let raw_keys: Vec<[u8; 10]> = keys
            .iter()
            .map(|&(seg, attr_id, block)| column_key(seg, attr_id, block))
            .collect();
        let results = self.db.batched_multi_get_cf(cf, raw_keys.iter(), sorted_input);
        let mut out = Vec::with_capacity(keys.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    pub fn get_vector(&self, row: RowId) -> Result<Option<Vec<f32>>> {
        let is_chunked = self.segments.snapshot().get(row.seg()).is_some_and(|e| {
            matches!(
                e.meta.state,
                SegmentState::Sealed | SegmentState::Building | SegmentState::Forwarding
            )
        });
        let cf = self.cf(CF_SLABS)?;
        if is_chunked {
            let key = vector_chunk_key(row.seg(), row.vector_chunk_idx());
            let Some(slice) = self.db.get_pinned_cf(cf, key).map_err(map_db_err)? else {
                return Ok(None);
            };
            let view = VectorChunkView::parse(&slice, self.dim, self.vector_dtype)?;
            let Some(vb) = view.vector_view(row.vector_chunk_slot()) else {
                return Ok(None);
            };
            return Ok(Some(vb.decode_f32(self.dim)?));
        }
        match self
            .db
            .get_pinned_cf(cf, open_vector_key(row))
            .map_err(map_db_err)?
        {
            Some(slice) => Ok(Some(decode_f32_slice(&slice, self.dim)?)),
            None => Ok(None),
        }
    }

    /// Raw point-lookup multi-get against `cf_slabs` 0x03 open-segment vectors.
    pub fn multi_get_vectors_pinned(
        &self,
        sorted_rows: &[RowId],
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        self.batched_multi_get_open_vectors_pinned(sorted_rows, true)
    }

    /// Fetch raw `cf_slabs` 0x04 RaBitQ blobs for `(seg, chunk_idx)` coordinates.
    pub fn multi_get_rabitq_chunks_pinned(
        &self,
        keys: &[(SegmentId, u32)],
        sorted_input: bool,
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_SLABS)?;
        let raw_keys: Vec<[u8; 9]> = keys
            .iter()
            .map(|&(seg, chunk)| rabitq_chunk_key(seg, chunk))
            .collect();
        let results = self
            .db
            .batched_multi_get_cf(cf, raw_keys.iter(), sorted_input);
        let mut out = Vec::with_capacity(keys.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    /// Borrow the resident `cf_slabs` 0x04 RaBitQ cache for read-only scoring.
    #[inline]
    pub fn rabitq_code_cache(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, crate::storage::rabitq_cache::RabitqCodeCache> {
        self.rabitq_code_cache
            .read()
            .expect("rabitq_code_cache poisoned")
    }

    /// Ensure every sealed segment in `segs` has its contiguous flat 4-bit RaBitQ slab
    /// loaded into `rabitq_code_cache`, returning any slabs larger than cache capacity.
    pub fn ensure_rabitq_segments_cached(
        &self,
        segs: &[SegmentId],
        snap: &SegmentTableSnapshot,
    ) -> Result<RabitqOverflowMap> {
        let mut overflow = std::collections::HashMap::new();
        if segs.is_empty() || self.rabitq_words == 0 {
            return Ok(overflow);
        }
        let missing: Vec<SegmentId> = {
            let guard = self.rabitq_code_cache();
            segs.iter()
                .copied()
                .filter(|&seg| guard.segment_slab(seg).is_none())
                .collect()
        };
        if missing.is_empty() {
            return Ok(overflow);
        }

        let cf = self.cf(CF_SLABS)?;
        let stride = rabitq_slot_stride(self.rabitq_words);
        let chunk_rows = izzydb_core::config::RABITQ_CHUNK_SIZE;
        let nan_bytes = f32::NAN.to_le_bytes();
        let mut loaded: Vec<(SegmentId, Arc<[u8]>)> = Vec::with_capacity(missing.len());

        for seg in missing {
            let row_count = snap.get(seg).map_or(0, |e| e.meta.row_count) as usize;
            if row_count == 0 {
                loaded.push((seg, Arc::from(&[][..])));
                continue;
            }
            let mut slab = vec![0u8; row_count * stride];
            for slot in 0..row_count {
                slab[slot * stride..slot * stride + 4].copy_from_slice(&nan_bytes);
            }
            let seg_bytes = seg.to_be_bytes();
            let mut start = [0u8; 9];
            start[0] = SLAB_RABITQ_CODES_TAG;
            start[1..5].copy_from_slice(&seg_bytes);
            let iter = self
                .db
                .iterator_cf(cf, IteratorMode::From(&start, rocksdb::Direction::Forward));
            for item in iter {
                let (k, v) = item.map_err(map_db_err)?;
                if k.len() != 9
                    || k[0] != SLAB_RABITQ_CODES_TAG
                    || k[1..5] != seg_bytes[..]
                {
                    break;
                }
                let (k_seg, chunk_idx) = decode_rabitq_chunk_key(&k)?;
                if k_seg != seg {
                    break;
                }
                let view = RabitqChunkView::parse(&v, self.rabitq_words)?;
                let base_slot = (chunk_idx as usize) * chunk_rows;
                let copy_slots = view.chunk_len().min(row_count.saturating_sub(base_slot));
                let dst_off = base_slot * stride;
                let payload = &view.payload_bytes()[..copy_slots * stride];
                slab[dst_off..dst_off + payload.len()].copy_from_slice(payload);
            }
            loaded.push((seg, Arc::from(slab)));
        }

        let mut guard = self
            .rabitq_code_cache
            .write()
            .expect("rabitq_code_cache poisoned");
        for (seg, slab) in loaded {
            if !guard.insert_segment(seg, Arc::clone(&slab)) {
                overflow.insert(seg, slab);
            }
        }
        Ok(overflow)
    }

    /// Fetch vectors for `sorted_rows` (ascending [`RowId`] order) from either
    /// `cf_slabs` 0x02 chunks (for sealed/forwarding segments) or 0x03 open vectors,
    /// invoking `visit(idx, opt_bytes)` in `sorted_rows` order without copying vector payloads.
    pub fn visit_vectors_pinned(
        &self,
        sorted_rows: &[RowId],
        visit: impl FnMut(usize, Option<VectorBytes<'_>>) -> Result<()>,
    ) -> Result<()> {
        if sorted_rows.is_empty() {
            return Ok(());
        }
        let seg_snap = self.segment_snapshot();
        self.visit_vectors_pinned_with_snapshot(&seg_snap, sorted_rows, visit)
    }

    /// [`visit_vectors_pinned`] against an already captured [`SegmentTableSnapshot`], avoiding a
    /// fresh segment-table snapshot acquisition for each rerank wave.
    pub fn visit_vectors_pinned_with_snapshot(
        &self,
        seg_snap: &SegmentTableSnapshot,
        sorted_rows: &[RowId],
        visit: impl FnMut(usize, Option<VectorBytes<'_>>) -> Result<()>,
    ) -> Result<()> {
        self.visit_vectors_pinned_with_snapshot_counted(seg_snap, sorted_rows, visit, None)
    }

    /// [`visit_vectors_pinned_with_snapshot`] that also accumulates the number of distinct
    /// `cf_slabs` 0x02 chunk keys fetched into `vector_chunks_read` when a counter is supplied.
    pub fn visit_vectors_pinned_with_snapshot_counted(
        &self,
        seg_snap: &SegmentTableSnapshot,
        sorted_rows: &[RowId],
        mut visit: impl FnMut(usize, Option<VectorBytes<'_>>) -> Result<()>,
        vector_chunks_read: Option<&mut usize>,
    ) -> Result<()> {
        if sorted_rows.is_empty() {
            return Ok(());
        }

        #[derive(Clone, Copy)]
        enum RowVecRef {
            Chunk(usize, usize),
            Open(usize),
        }

        let mut last_seg: Option<(SegmentId, bool)> = None;
        let mut last_chunk: Option<(SegmentId, u32)> = None;
        let mut raw_chunk_keys: Vec<[u8; 9]> = Vec::new();
        let mut open_rows: Vec<RowId> = Vec::new();
        let mut refs: Vec<RowVecRef> = Vec::with_capacity(sorted_rows.len());

        for &row in sorted_rows {
            let seg = row.seg();
            let is_chunked = match last_seg {
                Some((s, c)) if s == seg => c,
                _ => {
                    let c = seg_snap.get(seg).is_some_and(|e| {
                        matches!(
                            e.meta.state,
                            SegmentState::Sealed
                                | SegmentState::Building
                                | SegmentState::Forwarding
                        )
                    });
                    last_seg = Some((seg, c));
                    c
                }
            };
            if is_chunked {
                let chunk = row.vector_chunk_idx();
                let slot = row.vector_chunk_slot();
                if last_chunk != Some((seg, chunk)) {
                    last_chunk = Some((seg, chunk));
                    raw_chunk_keys.push(vector_chunk_key(seg, chunk));
                }
                refs.push(RowVecRef::Chunk(raw_chunk_keys.len() - 1, slot));
            } else {
                let open_idx = open_rows.len();
                open_rows.push(row);
                refs.push(RowVecRef::Open(open_idx));
            }
        }

        if let Some(count) = vector_chunks_read {
            *count += raw_chunk_keys.len();
        }
        let mut chunk_slices: Vec<Option<DBPinnableSlice<'_>>> =
            Vec::with_capacity(raw_chunk_keys.len());
        if !raw_chunk_keys.is_empty() {
            let cf = self.cf(CF_SLABS)?;
            let mut ro = self.async_read_options();
            // Exact-vector rerank reads are point-in-time and scattered across the whole
            // 358 GiB vector set. Filling the shared block cache with these one-shot chunks
            // evicts the hot ~42 GiB leaf-entry blocks; keep them out of the cache.
            ro.fill_cache(false);
            for res in self.db.batched_multi_get_cf_opt(cf, raw_chunk_keys.iter(), true, &ro) {
                chunk_slices.push(res.map_err(map_db_err)?);
            }
        }
        let mut chunk_views: Vec<Option<VectorChunkView<'_>>> =
            Vec::with_capacity(chunk_slices.len());
        for opt_slice in &chunk_slices {
            match opt_slice.as_deref() {
                Some(bytes) => chunk_views.push(Some(VectorChunkView::parse(
                    bytes,
                    self.dim,
                    self.vector_dtype,
                )?)),
                None => chunk_views.push(None),
            }
        }

        let open_slices = if open_rows.is_empty() {
            Vec::new()
        } else {
            self.batched_multi_get_open_vectors_pinned(&open_rows, true)?
        };

        for (idx, row_ref) in refs.into_iter().enumerate() {
            match row_ref {
                RowVecRef::Chunk(cidx, slot) => {
                    let opt_vb = chunk_views[cidx].as_ref().and_then(|v| v.vector_view(slot));
                    visit(idx, opt_vb)?;
                }
                RowVecRef::Open(oidx) => {
                    let opt_vb = open_slices[oidx]
                        .as_deref()
                        .map(|b| VectorBytes::new(b, VectorStorageDtype::F32));
                    visit(idx, opt_vb)?;
                }
            }
        }
        Ok(())
    }

    fn batched_multi_get_row_pinned(
        &self,
        cf_name: &str,
        rows: &[RowId],
        sorted_input: bool,
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(cf_name)?;
        let keys: Vec<[u8; 9]> = rows.iter().map(|&r| row_key(r)).collect();
        let results = self.db.batched_multi_get_cf(cf, keys.iter(), sorted_input);
        let mut out = Vec::with_capacity(rows.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    fn batched_multi_get_open_vectors_pinned(
        &self,
        rows: &[RowId],
        sorted_input: bool,
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_SLABS)?;
        let keys: Vec<[u8; 9]> = rows.iter().map(|&r| open_vector_key(r)).collect();
        let results = self.db.batched_multi_get_cf(cf, keys.iter(), sorted_input);
        let mut out = Vec::with_capacity(rows.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    pub fn get_doc_id_block(
        &self,
        seg: SegmentId,
        block: u32,
    ) -> Result<Option<Arc<[DocId; ROW_BLOCK_SIZE]>>> {
        if let Some(cached) = self
            .doc_id_block_cache
            .read()
            .expect("doc_id_block_cache poisoned")
            .get(&(seg, block))
        {
            return Ok(Some(cached));
        }
        let cf = self.cf(CF_SLABS)?;
        let Some(bytes) = self
            .db
            .get_pinned_cf(cf, doc_id_block_key(seg, block))
            .map_err(map_db_err)?
        else {
            return Ok(None);
        };
        let decoded = decode_doc_id_block(&bytes)?;
        let arc: Arc<[DocId; ROW_BLOCK_SIZE]> = Arc::from(decoded);
        self.doc_id_block_cache
            .write()
            .expect("doc_id_block_cache poisoned")
            .insert((seg, block), Arc::clone(&arc));
        Ok(Some(arc))
    }

    /// Resolve a slice of [`RowId`]s to [`DocId`]s through the bounded `doc_id_block_cache`.
    pub fn resolve_doc_ids(&self, rows: &[RowId]) -> Result<Vec<Option<DocId>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(rows.len());
        let mut last_key: Option<(SegmentId, u32)> = None;
        let mut last_blk: Option<Arc<[DocId; ROW_BLOCK_SIZE]>> = None;
        for &row in rows {
            let key = (row.seg(), row.block_idx());
            if last_key != Some(key) {
                last_key = Some(key);
                last_blk = self.get_doc_id_block(key.0, key.1)?;
            }
            out.push(last_blk.as_ref().map(|blk| blk[row.slot() as usize]));
        }
        Ok(out)
    }

    pub fn get_internal_node(&self, node_id: NodeId) -> Result<Option<PackedInternalNode>> {
        let key = tagged_key::<5>(INTERNAL_NODE_TAG, &node_key(node_id));
        match self.db.get_pinned(key).map_err(map_db_err)? {
            Some(bytes) => Ok(Some(PackedInternalNode::decode(
                &bytes,
                self.dim,
                self.rabitq_words,
            )?)),
            None => Ok(None),
        }
    }

    pub fn get_routing_ref(&self) -> Result<Option<Vec<f32>>> {
        if self.dim == 0 {
            return Ok(None);
        }
        match self.db.get_pinned(ROUTING_REF_KEY).map_err(map_db_err)? {
            Some(bytes) => Ok(Some(decode_f32_slice(&bytes, self.dim)?)),
            None => Ok(None),
        }
    }

    pub fn get_leaf_node(&self, leaf_id: NodeId) -> Result<Option<PackedLeafNode>> {
        let cf = self.cf(CF_LEAF_ENTRIES)?;
        match self
            .db
            .get_pinned_cf(cf, node_key(leaf_id))
            .map_err(map_db_err)?
        {
            Some(bytes) => Ok(Some(PackedLeafNode::decode(
                &bytes,
                self.dim,
                self.padded_dim,
                self.rabitq_words,
            )?)),
            None => Ok(None),
        }
    }

    pub fn multi_get_leaf_nodes_pinned(
        &self,
        sorted_leaf_ids: &[NodeId],
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if sorted_leaf_ids.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_LEAF_ENTRIES)?;
        let keys: Vec<[u8; 4]> = sorted_leaf_ids.iter().map(|&id| node_key(id)).collect();
        let ro = self.async_read_options();
        let results = self.db.batched_multi_get_cf_opt(cf, keys.iter(), true, &ro);
        let mut out = Vec::with_capacity(sorted_leaf_ids.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    /// Fixed-width inline scalar attributes colocated with leaf slots.
    #[inline]
    pub fn leaf_attr_specs(&self) -> Vec<LeafAttrSpec> {
        self.leaf_attr_specs
            .read()
            .expect("leaf_attr_specs poisoned")
            .clone()
    }

    /// Replace the leaf-colocated attribute specification list (after schema reconciliation).
    pub fn set_leaf_attr_specs(&self, specs: Vec<LeafAttrSpec>) {
        *self
            .leaf_attr_specs
            .write()
            .expect("leaf_attr_specs poisoned") = specs;
    }

    /// Look up the cached filter summary for `node_id`.
    #[inline]
    pub fn get_node_summary(&self, node_id: NodeId) -> Option<std::sync::Arc<NodeSummary>> {
        self.node_summaries
            .read()
            .expect("node_summaries poisoned")
            .get(node_id)
    }

    /// Hold a read guard over the dense summary cache for one search traversal.
    #[inline]
    pub fn node_summaries_guard(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, super::NodeSummaryCache> {
        self.node_summaries
            .read()
            .expect("node_summaries poisoned")
    }

    /// Batch pinned `multi_get` against `cf_records` 0x02 for
    /// `REC_BSI_TAG || seg(4) || attr(2) || chunk(4) || plane(1)` keys in ascending order.
    pub fn multi_get_bsi_planes_pinned(
        &self,
        keys: &[(SegmentId, AttrId, u32, u8)],
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_RECORDS)?;
        let raw_keys: Vec<[u8; 12]> = keys
            .iter()
            .map(|&(seg, attr_id, chunk, plane)| crate::bsi::bsi_key(seg, attr_id, chunk, plane))
            .collect();
        let results = self.db.batched_multi_get_cf(cf, raw_keys.iter(), true);
        let mut out = Vec::with_capacity(keys.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    /// Read one BSI plane from `cf_records` 0x02.
    pub fn get_bsi_plane(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
        plane: u8,
    ) -> Result<Option<Vec<u8>>> {
        let cf = self.cf(CF_RECORDS)?;
        self.db
            .get_cf(cf, crate::bsi::bsi_key(seg, attr_id, chunk, plane))
            .map_err(map_db_err)
    }

    /// Visit every `cf_records` 0x02 BSI plane in key order.
    pub fn visit_bsi_planes(
        &self,
        mut visit: impl FnMut(SegmentId, AttrId, u32, u8, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.visit_cf_prefix_raw(CF_RECORDS, &[REC_BSI_TAG], |key, value| {
            let (seg, attr_id, chunk, plane) = crate::bsi::decode_bsi_key(key)
                .ok_or_else(|| TreeError::CorruptedData("invalid cf_records 0x02 BSI key".into()))?;
            visit(seg, attr_id, chunk, plane, value)
        })
    }
}
