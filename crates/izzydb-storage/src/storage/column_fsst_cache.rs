//! Bounded FIFO cache of decoded chunk FSST symbol tables (`cf_columns` FSST blobs).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use izzydb_core::config::{AttrId, SegmentId};
use izzydb_core::error::Result;

use crate::codec::column_fsst_key;
use crate::column::ColumnFsstTable;

use super::*;

/// Default memory budget for decoded chunk FSST symbol tables (16 MiB).
pub const DEFAULT_COLUMN_FSST_CACHE_BYTES: usize = 16 * 1024 * 1024;

type FsstKey = (SegmentId, AttrId, u32);

/// Process-wide bounded FIFO cache mapping `(seg, attr_id, chunk)` to a decoded
/// [`ColumnFsstTable`].
///
/// Cache hits take only a shared lock on the enclosing [`std::sync::RwLock`]; eviction is
/// in insertion order, matching the other bounded codec caches. Negative lookups
/// (`None`) are cached too, so chunks that fell back to raw inline blocks do not
/// repeatedly hit RocksDB. Values are shared as `Arc<ColumnFsstTable>` with executors.
///
/// ```text
/// let table = storage.get_column_fsst(seg, attr_id, chunk)?; // Arc<ColumnFsstTable> or None
/// ```
pub struct ColumnFsstCache {
    /// Strict maximum resident byte budget before FIFO eviction.
    max_bytes: usize,
    /// Current sum of entry weights (`byte_size + 64` per cached key).
    used_bytes: usize,
    /// Cached table values keyed by `(seg, attr_id, chunk)`; outer `None` caches negatives.
    entries: HashMap<FsstKey, (Option<Arc<ColumnFsstTable>>, usize)>,
    /// FIFO insertion order from oldest to newest.
    order: VecDeque<FsstKey>,
}

impl ColumnFsstCache {
    /// Create an empty cache bounded by `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Look up a cached entry under a shared lock.
    pub fn get(&self, key: &FsstKey) -> Option<Option<Arc<ColumnFsstTable>>> {
        self.entries.get(key).map(|(v, _)| v.clone())
    }

    /// Insert or replace a cached entry, evicting oldest inserted keys as needed.
    pub fn insert(&mut self, key: FsstKey, value: Option<Arc<ColumnFsstTable>>) {
        let weight = value.as_ref().map_or(0, |table| table.byte_size()) + 64;
        if weight > self.max_bytes {
            return;
        }
        if let Some((_, old_weight)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_weight);
            self.order.retain(|k| k != &key);
        }
        while self.used_bytes.saturating_add(weight) > self.max_bytes {
            let Some(old_key) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old_weight)) = self.entries.remove(&old_key) {
                self.used_bytes = self.used_bytes.saturating_sub(old_weight);
            }
        }
        self.entries.insert(key, (value, weight));
        self.used_bytes += weight;
        self.order.push_back(key);
    }

    /// Drop one cached FSST table entry.
    pub fn remove(&mut self, key: &FsstKey) {
        if let Some((_, weight)) = self.entries.remove(key) {
            self.used_bytes = self.used_bytes.saturating_sub(weight);
            self.order.retain(|k| k != key);
        }
    }

    /// Drop every cached FSST table belonging to `seg`.
    pub fn remove_segment(&mut self, seg: SegmentId) {
        let keys: Vec<FsstKey> = self
            .entries
            .keys()
            .filter(|&&(s, _, _)| s == seg)
            .copied()
            .collect();
        for key in keys {
            self.remove(&key);
        }
    }
}

impl Storage {
    /// Fetch and decode a chunk FSST symbol table for `(seg, attr_id, chunk)`, serving
    /// from the bounded `ColumnFsstCache` when resident. Caches missing tables
    /// (`Ok(None)`) for raw-fallback chunks.
    pub fn get_column_fsst(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<Option<Arc<ColumnFsstTable>>> {
        let key = (seg, attr_id, chunk);
        {
            let cache = self
                .column_fsst_cache
                .read()
                .expect("column_fsst_cache poisoned");
            if let Some(hit) = cache.get(&key) {
                return Ok(hit);
            }
        }
        let cf = self.cf(CF_COLUMNS)?;
        let loaded = match self
            .db
            .get_pinned_cf(cf, column_fsst_key(seg, attr_id, chunk))
            .map_err(map_db_err)?
        {
            Some(bytes) => Some(Arc::new(ColumnFsstTable::parse(&bytes)?)),
            None => None,
        };
        {
            let mut cache = self
                .column_fsst_cache
                .write()
                .expect("column_fsst_cache poisoned");
            if let Some(hit) = cache.get(&key) {
                return Ok(hit);
            }
            cache.insert(key, loaded.clone());
        }
        Ok(loaded)
    }

    /// Invalidate one cached chunk FSST table after a chunk table write.
    pub fn invalidate_column_fsst(&self, seg: SegmentId, attr_id: AttrId, chunk: u32) {
        let mut cache = self
            .column_fsst_cache
            .write()
            .expect("column_fsst_cache poisoned");
        cache.remove(&(seg, attr_id, chunk));
    }

    /// Drop every cached chunk FSST table for a retired/dropped segment.
    pub fn invalidate_segment_column_fssts(&self, seg: SegmentId) {
        let mut cache = self
            .column_fsst_cache
            .write()
            .expect("column_fsst_cache poisoned");
        cache.remove_segment(seg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Arc<ColumnFsstTable> {
        Arc::new(ColumnFsstTable::train(&[
            b"https://example.com/a/b/c".as_slice()
        ]))
    }

    #[test]
    fn fsst_cache_fifo_negative_and_segment_invalidation() {
        let mut cache = ColumnFsstCache::new(1024 * 1024);
        let t = table();
        cache.insert((0, 1, 0), Some(t));
        cache.insert((0, 1, 1), None);
        assert!(cache.get(&(0, 1, 0)).unwrap().is_some());
        assert!(matches!(cache.get(&(0, 1, 1)), Some(None)));
        assert!(cache.get(&(9, 9, 9)).is_none());

        // Eviction: many tables exceed the tiny budget; oldest is evicted first.
        let mut small = ColumnFsstCache::new(table().byte_size() + 64);
        small.insert((0, 1, 0), Some(table()));
        small.insert((0, 1, 1), Some(table()));
        assert!(small.get(&(0, 1, 0)).is_none());
        assert!(small.get(&(0, 1, 1)).unwrap().is_some());

        cache.remove_segment(0);
        assert!(cache.get(&(0, 1, 0)).is_none());
        assert!(cache.get(&(0, 1, 1)).is_none());
    }
}
