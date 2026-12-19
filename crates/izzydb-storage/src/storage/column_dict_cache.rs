//! Bounded FIFO cache of decoded chunk dictionaries (`cf_columns` dictionary blobs).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use izzydb_core::config::{AttrId, SegmentId};
use izzydb_core::error::Result;

use crate::codec::column_dict_key;
use crate::column::ColumnDict;

use super::*;

/// Default memory budget for decoded chunk dictionaries (32 MiB).
pub const DEFAULT_COLUMN_DICT_CACHE_BYTES: usize = 32 * 1024 * 1024;

type DictKey = (SegmentId, AttrId, u32);

/// Process-wide bounded FIFO cache mapping `(seg, attr_id, chunk)` to a decoded [`ColumnDict`].
///
/// Cache hits take only a shared lock on the enclosing [`std::sync::RwLock`]; eviction is in
/// insertion order, matching the other bounded codec caches. Negative lookups (`None`) are
/// cached too, so chunks that fell back to raw inline blocks do not repeatedly hit RocksDB.
/// Values are shared as `Arc<ColumnDict>` with query executors.
///
/// ```text
/// let dict = storage.get_column_dict(seg, attr_id, chunk)?; // Arc<ColumnDict> or None
/// ```
pub struct ColumnDictCache {
    /// Strict maximum resident byte budget before FIFO eviction.
    max_bytes: usize,
    /// Current sum of entry weights (`byte_size + 64` per cached key).
    used_bytes: usize,
    /// Cached dictionary values keyed by `(seg, attr_id, chunk)`; outer `None` caches negatives.
    entries: HashMap<DictKey, (Option<Arc<ColumnDict>>, usize)>,
    /// FIFO insertion order from oldest to newest.
    order: VecDeque<DictKey>,
}

impl ColumnDictCache {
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
    pub fn get(&self, key: &DictKey) -> Option<Option<Arc<ColumnDict>>> {
        self.entries.get(key).map(|(v, _)| v.clone())
    }

    /// Insert or replace a cached entry, evicting oldest inserted keys as needed.
    pub fn insert(&mut self, key: DictKey, value: Option<Arc<ColumnDict>>) {
        let weight = value.as_ref().map_or(0, |dict| dict.byte_size()) + 64;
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

    /// Drop one cached dictionary entry.
    pub fn remove(&mut self, key: &DictKey) {
        if let Some((_, weight)) = self.entries.remove(key) {
            self.used_bytes = self.used_bytes.saturating_sub(weight);
            self.order.retain(|k| k != key);
        }
    }

    /// Drop every cached dictionary belonging to `seg`.
    pub fn remove_segment(&mut self, seg: SegmentId) {
        let keys: Vec<DictKey> = self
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
    /// Fetch and decode a chunk dictionary for `(seg, attr_id, chunk)`, serving from the bounded
    /// `ColumnDictCache` when resident. Caches missing dictionaries (`Ok(None)`).
    pub fn get_column_dict(
        &self,
        seg: SegmentId,
        attr_id: AttrId,
        chunk: u32,
    ) -> Result<Option<Arc<ColumnDict>>> {
        let key = (seg, attr_id, chunk);
        {
            let cache = self
                .column_dict_cache
                .read()
                .expect("column_dict_cache poisoned");
            if let Some(hit) = cache.get(&key) {
                return Ok(hit);
            }
        }
        let cf = self.cf(CF_COLUMNS)?;
        let loaded = match self
            .db
            .get_pinned_cf(cf, column_dict_key(seg, attr_id, chunk))
            .map_err(map_db_err)?
        {
            Some(bytes) => Some(Arc::new(ColumnDict::parse(&bytes)?)),
            None => None,
        };
        {
            let mut cache = self
                .column_dict_cache
                .write()
                .expect("column_dict_cache poisoned");
            if let Some(hit) = cache.get(&key) {
                return Ok(hit);
            }
            cache.insert(key, loaded.clone());
        }
        Ok(loaded)
    }

    /// Invalidate one cached chunk dictionary after an in-place dictionary update.
    pub fn invalidate_column_dict(&self, seg: SegmentId, attr_id: AttrId, chunk: u32) {
        let mut cache = self
            .column_dict_cache
            .write()
            .expect("column_dict_cache poisoned");
        cache.remove(&(seg, attr_id, chunk));
    }

    /// Drop every cached chunk dictionary for a retired/dropped segment.
    pub fn invalidate_segment_column_dicts(&self, seg: SegmentId) {
        let mut cache = self
            .column_dict_cache
            .write()
            .expect("column_dict_cache poisoned");
        cache.remove_segment(seg);
    }
}
