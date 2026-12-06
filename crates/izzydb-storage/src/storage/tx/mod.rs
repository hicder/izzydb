mod commit;
mod fts;
mod nodes;
mod postings;
mod rows;
mod segments;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};

use roaring::RoaringBitmap;

use izzydb_core::config::{
    AttrId, DocId, NodeId, ROW_BLOCK_SIZE, RowBlock, RowId, SegmentId, SkipChunk, TermId,
};
use izzydb_core::error::{Result, TreeError};

use crate::codec::{Manifest, SegmentMeta, ZoneEntry};
use crate::node::{AnnMeta, PackedInternalNode, PackedLeafNode};

use super::Storage;

/// Read-your-own-writes overlay for staging a collection transaction and updating its caches.
///
/// ```text
/// tx.adjust_attr_count(&attr_key, 1);
/// let (manifest, ann_meta) = tx.commit()?;
/// ```
pub struct TxContext<'a> {
    /// Underlying collection storage.
    storage: &'a Storage,
    /// Published internal ANN nodes updated at commit.
    internal_cache: &'a mut HashMap<NodeId, PackedInternalNode>,
    /// Published leaf-to-parent links updated at commit.
    leaf_parent: &'a mut HashMap<NodeId, NodeId>,
    /// Transaction view of the collection manifest.
    manifest: Manifest,
    /// Whether the manifest must be persisted.
    manifest_dirty: bool,
    /// Transaction view of ANN metadata, if configured.
    ann_meta: Option<AnnMeta>,
    /// Whether ANN metadata must be persisted.
    ann_meta_dirty: bool,
    /// Replacement routing reference centroid.
    dirty_routing_ref: Option<Vec<f32>>,
    /// Loaded or staged internal nodes, including deletions.
    internal_nodes: HashMap<NodeId, Option<PackedInternalNode>>,
    /// Internal nodes that must be persisted.
    dirty_internal: HashSet<NodeId>,
    /// Loaded or staged ANN leaves, including deletions.
    leaf_nodes: HashMap<NodeId, Option<PackedLeafNode>>,
    /// Leaves that must be persisted and summarized.
    dirty_leaf: HashSet<NodeId>,
    /// Encoded merge operands for rows patched in place.
    row_patches: BTreeMap<RowId, Vec<u8>>,
    /// Encoded merge operands keyed by column block.
    column_patches: BTreeMap<[u8; 10], Vec<u8>>,
    /// Local IDs to add and remove for each changed posting.
    posting_patches: BTreeMap<Vec<u8>, (RoaringBitmap, RoaringBitmap)>,
    /// Materialized row values, including patched rows and deletes.
    dirty_rows: BTreeMap<RowId, Option<Vec<u8>>>,
    /// Staged vectors or deletions keyed by row.
    dirty_vectors: BTreeMap<RowId, Option<Vec<f32>>>,
    /// Staged sealed vector payloads.
    dirty_vector_chunks: BTreeMap<(SegmentId, u32), Vec<u8>>,
    /// Staged sealed RaBitQ code payloads.
    dirty_rabitq_chunks: BTreeMap<(SegmentId, u32), Vec<u8>>,
    /// Segments whose vector chunks supersede individual vectors.
    sealed_vector_chunk_segs: HashSet<SegmentId>,
    /// Document-to-row bindings and deletions.
    dirty_id_map: BTreeMap<DocId, Option<RowId>>,
    /// Staged row-to-document ID blocks.
    dirty_doc_id_blocks: BTreeMap<(SegmentId, u32), Box<[DocId; ROW_BLOCK_SIZE]>>,
    /// Changed or removed segment metadata.
    dirty_seg_meta: BTreeMap<SegmentId, Option<SegmentMeta>>,
    /// Updated tombstone bitmaps keyed by segment.
    dirty_seg_deletes: BTreeMap<SegmentId, RoaringBitmap>,
    /// Updated set of retired segments.
    dirty_dropped_segments: Option<RoaringBitmap>,
    /// Local IDs to append to existing postings for newly allocated rows.
    dirty_postings: BTreeMap<Vec<u8>, RoaringBitmap>,
    /// Staged zone bounds for ordered values.
    dirty_zone: BTreeMap<(SegmentId, AttrId, u8), ZoneEntry>,
    /// Zone records to remove.
    dirty_zone_deletes: HashSet<(SegmentId, AttrId, u8)>,
    /// Net live-count changes keyed by encoded value.
    dirty_attr_count_deltas: BTreeMap<Vec<u8>, i64>,
    /// Cached or staged FTS metadata.
    fts_meta_bytes: Option<Vec<u8>>,
    /// Whether FTS metadata must be persisted.
    fts_meta_dirty: bool,
    /// Staged term dictionary entries and deletions.
    dirty_fts_terms: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
    /// Staged skip chunks and deletions.
    dirty_fts_skips: BTreeMap<(TermId, SkipChunk), Option<Vec<u8>>>,
    /// Staged text postings and deletions.
    dirty_fts_postings: BTreeMap<(TermId, RowBlock), Option<Vec<u8>>>,
    /// Staged token positions and deletions.
    dirty_fts_positions: BTreeMap<(TermId, RowBlock), Option<Vec<u8>>>,
    /// Staged document length blocks and deletions.
    dirty_fts_doc_lens: BTreeMap<(AttrId, RowBlock), Option<Vec<u8>>>,
    /// Full column block writes, such as during seal.
    dirty_columns: BTreeMap<[u8; 10], Vec<u8>>,
    /// Staged BSI plane writes and deletions.
    dirty_bsi: BTreeMap<(AttrId, SegmentId, u32, u8), Option<Vec<u8>>>,
    /// Segments to retire and FTS attributes with segment-scoped length data.
    retire_segments: Vec<(SegmentId, Vec<AttrId>)>,
}

impl<'a> TxContext<'a> {
    pub fn new(
        storage: &'a Storage,
        internal_cache: &'a mut HashMap<NodeId, PackedInternalNode>,
        leaf_parent: &'a mut HashMap<NodeId, NodeId>,
        manifest: Manifest,
        ann_meta: Option<AnnMeta>,
    ) -> Self {
        Self {
            storage,
            internal_cache,
            leaf_parent,
            manifest,
            manifest_dirty: false,
            ann_meta,
            ann_meta_dirty: false,
            dirty_routing_ref: None,
            internal_nodes: HashMap::new(),
            dirty_internal: HashSet::new(),
            leaf_nodes: HashMap::new(),
            dirty_leaf: HashSet::new(),
            row_patches: BTreeMap::new(),
            column_patches: BTreeMap::new(),
            posting_patches: BTreeMap::new(),
            dirty_rows: BTreeMap::new(),
            dirty_vectors: BTreeMap::new(),
            dirty_vector_chunks: BTreeMap::new(),
            dirty_rabitq_chunks: BTreeMap::new(),
            sealed_vector_chunk_segs: HashSet::new(),
            dirty_id_map: BTreeMap::new(),
            dirty_doc_id_blocks: BTreeMap::new(),
            dirty_seg_meta: BTreeMap::new(),
            dirty_seg_deletes: BTreeMap::new(),
            dirty_dropped_segments: None,
            dirty_postings: BTreeMap::new(),
            dirty_zone: BTreeMap::new(),
            dirty_zone_deletes: HashSet::new(),
            dirty_attr_count_deltas: BTreeMap::new(),
            fts_meta_bytes: None,
            fts_meta_dirty: false,
            dirty_fts_terms: BTreeMap::new(),
            dirty_fts_skips: BTreeMap::new(),
            dirty_fts_postings: BTreeMap::new(),
            dirty_fts_positions: BTreeMap::new(),
            dirty_fts_doc_lens: BTreeMap::new(),
            dirty_columns: BTreeMap::new(),
            dirty_bsi: BTreeMap::new(),
            retire_segments: Vec::new(),
        }
    }

    #[inline]
    pub fn storage(&self) -> &'a Storage {
        self.storage
    }

    #[inline]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    #[inline]
    pub fn manifest_mut(&mut self) -> &mut Manifest {
        self.manifest_dirty = true;
        &mut self.manifest
    }

    #[inline]
    pub fn ann_meta(&self) -> Option<&AnnMeta> {
        self.ann_meta.as_ref()
    }

    #[inline]
    pub fn ann_meta_mut(&mut self) -> Result<&mut AnnMeta> {
        self.ann_meta_dirty = true;
        self.ann_meta
            .as_mut()
            .ok_or_else(|| TreeError::InvalidConfig("collection has no vector index".into()))
    }

    pub fn alloc_node_id(&mut self) -> Result<NodeId> {
        let meta = self.ann_meta_mut()?;
        let id = meta.next_node_id;
        meta.next_node_id = id.checked_add(1).expect("NodeId u32 overflow");
        Ok(id)
    }
}


