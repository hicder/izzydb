//! FTS term/skip/position/doc-len reads and cursors.

use std::collections::HashMap;
use std::sync::Arc;

use rocksdb::{
    DBPinnableSlice, Direction,
    IteratorMode, ReadOptions,
};

use izzydb_core::config::{
    AttrId, RowBlock, SegmentId, SkipChunk, TermId,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_fts::TermRecord;

use crate::codec::{
    FTS_DOC_LEN_TAG, FTS_TERM_TAG, decode_fts_chunk_key, fts_chunk_term_prefix,
    fts_chunk_term_upper_bound, prefix_upper_bound,
};


use super::*;

impl Storage {
    pub fn get_fts_meta_bytes(&self) -> Result<Option<Vec<u8>>> {
        self.db.get(FTS_META_KEY).map_err(map_db_err)
    }

    pub fn get_fts_term_bytes(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.db.get(key).map_err(map_db_err)
    }

    pub fn multi_get_fts_term_bytes_sorted(
        &self,
        keys: &[Vec<u8>],
        mut on_item: impl FnMut(Option<&[u8]>) -> Result<()>,
    ) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let cf = self.cf(DEFAULT_CF_NAME)?;
        let sorted = keys.windows(2).all(|w| w[0] <= w[1]);
        let results = self.db.batched_multi_get_cf(cf, keys.iter(), sorted);
        for res in results {
            match res.map_err(map_db_err)? {
                Some(slice) => on_item(Some(&slice))?,
                None => on_item(None)?,
            }
        }
        Ok(())
    }

    pub fn scan_fts_term_prefix_bytes(
        &self,
        prefix: &[u8],
        scan_limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let cf = self.cf(DEFAULT_CF_NAME)?;
        let mut ro = ReadOptions::default();
        if let Some(bound) = prefix_upper_bound(prefix) {
            ro.set_iterate_upper_bound(bound);
        }
        let iter =
            self.db
                .iterator_cf_opt(cf, ro, IteratorMode::From(prefix, Direction::Forward));
        let mut out = Vec::new();
        for item in iter {
            let (k, v) = item.map_err(map_db_err)?;
            if !k.starts_with(prefix) {
                break;
            }
            out.push((k.to_vec(), v.to_vec()));
            if out.len() >= scan_limit {
                break;
            }
        }
        Ok(out)
    }

    pub fn get_fts_skip_bytes(&self, key: &[u8; 13]) -> Result<Option<Vec<u8>>> {
        let cf = self.cf(CF_POSTINGS)?;
        self.db.get_cf(cf, key).map_err(map_db_err)
    }

    pub fn all_fts_terms(&self) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut out = Vec::new();
        self.visit_cf_prefix_raw(DEFAULT_CF_NAME, &[FTS_TERM_TAG], |k, v| {
            out.push((k.to_vec(), v.to_vec()));
            Ok(())
        })?;
        Ok(out)
    }

    pub fn visit_fts_chunks_for_term(
        &self,
        term_id: TermId,
        mut visit: impl FnMut(SkipChunk, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let cf = self.cf(CF_POSTINGS)?;
        let prefix = fts_chunk_term_prefix(term_id);
        let mut ro = ReadOptions::default();
        ro.set_iterate_upper_bound(fts_chunk_term_upper_bound(term_id));
        let iter = self
            .db
            .iterator_cf_opt(cf, ro, IteratorMode::From(&prefix, Direction::Forward));
        for item in iter {
            let (k, v) = item.map_err(map_db_err)?;
            if k.len() != 13 || k[0..5] != prefix {
                break;
            }
            let (tid, chunk) = decode_fts_chunk_key(&k)?;
            if tid != term_id {
                break;
            }
            visit(chunk, &v)?;
        }
        Ok(())
    }

    pub fn get_fts_position_bytes(&self, key: &[u8; 13]) -> Result<Option<Vec<u8>>> {
        let cf = self.cf(CF_RECORDS)?;
        self.db.get_cf(cf, key).map_err(map_db_err)
    }

    pub fn multi_get_fts_positions_pinned(
        &self,
        keys: &[[u8; 13]],
    ) -> Result<Vec<Option<DBPinnableSlice<'_>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let cf = self.cf(CF_RECORDS)?;
        let sorted = keys.windows(2).all(|w| w[0] <= w[1]);
        let results = self.db.batched_multi_get_cf(cf, keys.iter(), sorted);
        let mut out = Vec::with_capacity(keys.len());
        for res in results {
            out.push(res.map_err(map_db_err)?);
        }
        Ok(out)
    }

    pub fn get_fts_doc_len_bytes(&self, key: &[u8; 10]) -> Result<Option<Vec<u8>>> {
        let key = tagged_key::<11>(FTS_DOC_LEN_TAG, key);
        self.db.get(key).map_err(map_db_err)
    }

    pub fn open_fts_skip_cursor(&self, record: TermRecord) -> Result<RocksSkipCursor<'_>> {
        self.open_fts_skip_cursor_in_range(record, 0, SegmentId::MAX)
    }

    pub fn open_fts_skip_cursor_in_range(
        &self,
        record: TermRecord,
        seg_start: SegmentId,
        seg_end: SegmentId,
    ) -> Result<RocksSkipCursor<'_>> {
        if let Some((bid, bytes)) = record.inline_block {
            return RocksSkipCursor::from_inline(
                &self.db,
                record.term_id,
                bid,
                bytes,
                seg_start,
                seg_end,
            );
        }
        RocksSkipCursor::open_out_of_line_range(&self.db, record.term_id, seg_start, seg_end)
    }

    pub fn open_fts_skip_cursors(&self, records: &[TermRecord]) -> Result<Vec<RocksSkipCursor<'_>>> {
        records
            .iter()
            .map(|r| self.open_fts_skip_cursor(r.clone()))
            .collect()
    }

    pub fn open_fts_skip_cursors_in_range(
        &self,
        records: &[TermRecord],
        seg_start: SegmentId,
        seg_end: SegmentId,
    ) -> Result<Vec<RocksSkipCursor<'_>>> {
        records
            .iter()
            .map(|r| self.open_fts_skip_cursor_in_range(r.clone(), seg_start, seg_end))
            .collect()
    }

    pub fn open_fts_doc_len_cursor(&self, attr_id: AttrId) -> Result<RocksDocLenCursor> {
        {
            let guard = self
                .fts_doc_lens_cache
                .read()
                .expect("fts_doc_lens_cache poisoned");
            if let Some(blocks) = guard.get(&attr_id) {
                return Ok(RocksDocLenCursor {
                    blocks: Arc::clone(blocks),
                });
            }
        }

        let mut write_guard = self
            .fts_doc_lens_cache
            .write()
            .expect("fts_doc_lens_cache poisoned");
        if let Some(blocks) = write_guard.get(&attr_id) {
            return Ok(RocksDocLenCursor {
                blocks: Arc::clone(blocks),
            });
        }

        let prefix = tagged_key::<3>(FTS_DOC_LEN_TAG, &attr_id.to_be_bytes());
        let mut blocks: HashMap<RowBlock, Box<[u8]>> = HashMap::new();
        self.visit_default(&prefix, |key, value| {
            if key.len() != 8 {
                return Err(TreeError::CorruptedData(format!(
                    "doc_len suffix expected 8 bytes, got {}",
                    key.len()
                )));
            }
            let seg = u32::from_be_bytes(key[0..4].try_into().unwrap());
            let blk = u32::from_be_bytes(key[4..8].try_into().unwrap());
            blocks.insert(RowBlock::new(seg, blk), value.into());
            Ok(())
        })?;
        let table = Arc::new(blocks);
        write_guard.insert(attr_id, Arc::clone(&table));
        Ok(RocksDocLenCursor { blocks: table })
    }
}
