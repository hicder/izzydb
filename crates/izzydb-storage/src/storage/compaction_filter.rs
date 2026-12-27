//! Orphan-cleanup compaction filters for segment-scoped keys.

use std::ffi::CStr;
use std::sync::{Arc, RwLock};

use roaring::RoaringBitmap;
use rocksdb::compaction_filter::{CompactionFilter, Decision};
use rocksdb::compaction_filter_factory::{CompactionFilterContext, CompactionFilterFactory};

use izzydb_core::config::SegmentId;

use crate::codec::{
    FTS_DOC_LEN_TAG, POSTING_ATTR_TAG, POSTING_FTS_SKIP_TAG, REC_BSI_TAG, REC_FTS_POS_TAG,
    REC_ROW_TAG, ZONE_TAG, split_posting_key,
};

pub(super) type FilterHandles<'a> = &'a Arc<RwLock<Arc<RoaringBitmap>>>;

#[derive(Clone, Copy)]
pub(super) enum OrphanFilterKind {
    DefaultCf,
    LeadingSeg,
    TaggedLeadingSeg,
    RecordsCf,
    PostingsCf,
}

/// Compaction filter that drops keys belonging to retired segments.
///
/// Used by segment-scoped column families (and segment-keyed tags in the `default` CF) so
/// RocksDB compaction reclaims orphaned keys left behind after segments are dropped, without
/// relying on explicit range deletes for every keyspace.
///
/// ```text
/// cf_slabs key [0x02 || seg=7 (4 B BE) || chunk=0 (4 B BE)], dropped={7}, kind=TaggedLeadingSeg
///   => Decision::Remove
/// cf_records key [0x01 || seg=7 (4 B BE) || local=0 (4 B BE)], dropped={7}, kind=RecordsCf
///   => Decision::Remove
/// cf_postings key [0x01 || attr=2 (2 B BE) || tag=5 || val || seg=7 (4 B BE)],
///   dropped={7}, kind=PostingsCf => Decision::Remove
/// ```
pub(super) struct OrphanCompactionFilter {
    /// Selects the key layout used to locate the segment ID in each key.
    pub(super) kind: OrphanFilterKind,
    /// Retired segment IDs whose remaining keys should be removed during compaction.
    pub(super) dropped: Arc<RoaringBitmap>,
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
            OrphanFilterKind::TaggedLeadingSeg => {
                key.len() >= 5
                    && self
                        .dropped
                        .contains(SegmentId::from_be_bytes([key[1], key[2], key[3], key[4]]))
            }
            OrphanFilterKind::RecordsCf => match key.first().copied() {
                Some(REC_ROW_TAG) | Some(REC_BSI_TAG) => {
                    key.len() >= 5
                        && self
                            .dropped
                            .contains(SegmentId::from_be_bytes([key[1], key[2], key[3], key[4]]))
                }
                Some(REC_FTS_POS_TAG) => {
                    key.len() >= 9
                        && self
                            .dropped
                            .contains(SegmentId::from_be_bytes([key[5], key[6], key[7], key[8]]))
                }
                _ => false,
            },
            OrphanFilterKind::PostingsCf => match key.first().copied() {
                Some(POSTING_ATTR_TAG) => split_posting_key(key)
                    .map(|(_, seg)| self.dropped.contains(seg))
                    .unwrap_or(false),
                Some(POSTING_FTS_SKIP_TAG) => {
                    key.len() >= 9
                        && self
                            .dropped
                            .contains(SegmentId::from_be_bytes([key[5], key[6], key[7], key[8]]))
                }
                _ => false,
            },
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

pub(super) struct OrphanCompactionFilterFactory {
    pub(super) kind: OrphanFilterKind,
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
