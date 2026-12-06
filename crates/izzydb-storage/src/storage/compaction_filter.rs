//! Orphan-cleanup compaction filters for segment-scoped keys.

use std::ffi::CStr;
use std::sync::{Arc, RwLock};

use roaring::RoaringBitmap;
use rocksdb::compaction_filter::{CompactionFilter, Decision};
use rocksdb::compaction_filter_factory::{CompactionFilterContext, CompactionFilterFactory};

use izzydb_core::config::SegmentId;

use crate::codec::{FTS_DOC_LEN_TAG, ZONE_TAG, split_posting_key};

pub(super) type FilterHandles<'a> = &'a Arc<RwLock<Arc<RoaringBitmap>>>;

#[derive(Clone, Copy)]
pub(super) enum OrphanFilterKind {
    DefaultCf,
    LeadingSeg,
    AttrPostings,
    FtsTermSeg,
}

/// Removes segment-scoped RocksDB records that belong to retired segments.
///
/// ```text
/// A cf_rows key for segment 7 is removed if the retired bitmap includes 7.
/// ```
pub(super) struct OrphanCompactionFilter {
    /// Determines how to extract a segment ID from a key.
    kind: OrphanFilterKind,
    /// Retired segment IDs visible to this compaction.
    dropped: Arc<RoaringBitmap>,
}

impl CompactionFilter for OrphanCompactionFilter {
    fn filter(&mut self, _level: u32, key: &[u8], _value: &[u8]) -> Decision {
        let remove = match self.kind {
            OrphanFilterKind::LeadingSeg => {
                key.len() >= 4
                    && self
                        .dropped
                        .contains(SegmentId::from_be_bytes([key[0], key[1], key[2], key[3]]))
            }
            OrphanFilterKind::AttrPostings => split_posting_key(key)
                .map(|(_, seg)| self.dropped.contains(seg))
                .unwrap_or(false),

            OrphanFilterKind::FtsTermSeg => {
                key.len() >= 8
                    && self
                        .dropped
                        .contains(SegmentId::from_be_bytes([key[4], key[5], key[6], key[7]]))
            }
            OrphanFilterKind::DefaultCf => match key.first().copied() {
                Some(FTS_DOC_LEN_TAG) => {
                    key.len() >= 7
                        && self
                            .dropped
                            .contains(SegmentId::from_be_bytes([key[3], key[4], key[5], key[6]]))
                }

                Some(ZONE_TAG) => {
                    key.len() >= 5
                        && self
                            .dropped
                            .contains(SegmentId::from_be_bytes([key[1], key[2], key[3], key[4]]))
                }

                _ => false,
            },
        };
        if remove {
            Decision::Remove
        } else {
            Decision::Keep
        }
    }

    fn name(&self) -> &CStr {
        c"izzydb_orphan_filter"
    }
}

/// Supplies a compaction filter with a snapshot of retired segments.
///
/// ```text
/// A cf_columns compaction uses the leading-segment key layout.
/// ```
pub(super) struct OrphanCompactionFilterFactory {
    /// Key layout for the filter’s column family.
    pub(super) kind: OrphanFilterKind,
    /// Shared source of retired-segment snapshots.
    pub(super) dropped: Arc<RwLock<Arc<RoaringBitmap>>>,
}

impl CompactionFilterFactory for OrphanCompactionFilterFactory {
    type Filter = OrphanCompactionFilter;

    fn create(&mut self, _context: CompactionFilterContext) -> Self::Filter {
        OrphanCompactionFilter {
            kind: self.kind,
            dropped: Arc::clone(&*self.dropped.read().expect("dropped_segments poisoned")),
        }
    }

    fn name(&self) -> &CStr {
        c"izzydb_orphan_filter_factory"
    }
}
