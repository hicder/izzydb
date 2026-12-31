//! High-level `Collection` API coordinating the RocksDB [`Storage`],
//! [`SegmentStore`], and secondary indexes (ANN, attribute index, FTS).

mod explain;
mod facets;
mod maintenance;
mod query;
mod read;
mod types;
mod write;

pub use types::*;
pub use write::BulkTxHelper;
use write::collect_hooks;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use izzydb_core::config::{DocId, NodeId, RowId, SegmentId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::metric::prepare_vector;
use izzydb_core::schema::{Attributes, CollectionConfig, CollectionSchema};
use izzydb_storage::codec::Manifest;
use izzydb_storage::node::{AnnMeta, PackedInternalNode};
use izzydb_storage::{SegmentTableSnapshot, Storage, TxContext};

use crate::attr_index::AttributeIndex;
use crate::column_ingest::{
    self, ColumnIngestBuilder, ColumnIngestJob, ColumnPublishStats,
};
use crate::fts_index::FtsIndex;
use crate::planner::PlanContext;
use crate::segments::SegmentStore;
use crate::tree::{
    AnnIndex,
    load_internal_caches,
};
use crate::CollectionStats;

/// Top-level document + segment + secondary index collection.
pub struct Collection {
    pub(crate) storage: Arc<Storage>,
    pub(crate) config: CollectionConfig,
    pub(crate) schema: CollectionSchema,
    pub(crate) segments: SegmentStore,
    pub(crate) manifest: Manifest,
    pub(crate) ann_meta: Option<AnnMeta>,
    pub(crate) ann: Option<AnnIndex>,
    pub(crate) attr_index: AttributeIndex,
    pub(crate) fts_index: FtsIndex,
    pub(crate) internal_cache: HashMap<NodeId, PackedInternalNode>,
    pub(crate) leaf_parent: HashMap<NodeId, NodeId>,
    pub(crate) flat_centroid_tree: Option<izzydb_storage::node::FlatCentroidTree>,
    pub(crate) centroid_graph: Option<izzydb_storage::node::CentroidGraph>,
}

impl Collection {
    /// Open or create a [`Collection`] at `path` with the given `config`.
    pub fn open(path: impl AsRef<Path>, config: CollectionConfig) -> Result<Self> {
        config.validate()?;
        let (storage, manifest, ann_meta) = Storage::open(path, &config)?;
        let schema = match storage.get_schema()? {
            Some(mut existing) => {
                let changed = existing.reconcile(&config)?;
                if changed {
                    storage.put_schema(&existing)?;
                }
                existing
            }
            None => {
                if manifest.total_rows > 0 {
                    return Err(TreeError::InvalidSchema(
                        "existing non-empty database has no CollectionSchema".into(),
                    ));
                }
                let created = CollectionSchema::from_config(&config)?;
                storage.put_schema(&created)?;
                created
            }
        };

        let storage = Arc::new(storage);
        let leaf_specs: Vec<izzydb_storage::LeafAttrSpec> = schema
            .entries()
            .iter()
            .filter(|e| {
                e.filterable && izzydb_storage::LeafAttrSpec::is_supported(e.attr_type)
            })
            .map(|e| izzydb_storage::LeafAttrSpec {
                attr_id: e.id,
                attr_type: e.attr_type,
            })
            .collect();
        storage.set_leaf_attr_specs(leaf_specs);
        let segments = SegmentStore::new(
            config.segment.seal_rows,
            config.segment.defer_column_build,
            config.bit_sliced_index,
        );
        let (ann, internal_cache, leaf_parent) = match (&config.vector, &ann_meta) {
            (Some(vcfg), Some(meta)) => {
                let ann = AnnIndex::new(vcfg.clone(), meta.rabitq_seed)?;
                let (internal_cache, leaf_parent) = load_internal_caches(&storage)?;
                (Some(ann), internal_cache, leaf_parent)
            }
            _ => (None, HashMap::new(), HashMap::new()),
        };
        let fts_index = FtsIndex::new().with_parallel_segments(config.fts_parallel_segments);
        let flat_centroid_tree = ann.as_ref().map(|ann| {
            izzydb_storage::node::FlatCentroidTree::build(
                &internal_cache,
                ann.config.dim,
                ann.quantizer.num_words(),
            )
        });
        // Reload the persisted centroid graph sidecar when it matches this config.
        // (Tree-structurally-changing commits delete it atomically, so a loaded
        // graph here cannot reference deleted leaves.)
        let centroid_graph = ann.as_ref().and_then(|ann| {
            storage.get_centroid_graph().filter(|g| {
                g.dim == ann.config.dim && g.metric == ann.config.metric
            })
        });
        Ok(Self {
            storage,
            config,
            schema,
            segments,
            manifest,
            ann_meta,
            ann,
            attr_index: AttributeIndex,
            fts_index,
            internal_cache,
            leaf_parent,
            flat_centroid_tree,
            centroid_graph,
        })
    }

    pub fn schema(&self) -> &CollectionSchema {
        &self.schema
    }

    pub fn collection_config(&self) -> &CollectionConfig {
        &self.config
    }

    pub fn vector_config(&self) -> Option<&TreeConfig> {
        self.config.vector.as_ref()
    }

    pub fn ann_meta(&self) -> Option<&AnnMeta> {
        self.ann_meta.as_ref()
    }

    /// Refresh the flat centroid arena after a commit, given the internal nodes the
    /// transaction actually mutated (captured from `TxContext` before commit).
    /// Commits that touched no internal node (pure deletes of vectors, attribute-only
    /// patches) skip the rebuild entirely; same-fanout centroid updates patch the
    /// arena in place via `upsert_node`; only structural changes (splits/merges,
    /// fanout or code-presence changes) fall back to a full rebuild.
    pub(crate) fn refresh_flat_centroid_tree(&mut self, changed_internals: &[NodeId]) {
        if changed_internals.is_empty() {
            return;
        }
        if let Some(flat) = &mut self.flat_centroid_tree {
            let mut upserted_all = true;
            for &id in changed_internals {
                match self.internal_cache.get(&id) {
                    Some(node) if flat.upsert_node(id, node) => {}
                    _ => {
                        upserted_all = false;
                        break;
                    }
                }
            }
            if upserted_all {
                return;
            }
        }
        self.rebuild_flat_centroid_tree();
    }

    /// Unconditionally rebuild the flat centroid arena (used after multi-transaction
    /// maintenance operations such as compaction, where per-transaction dirty sets
    /// are not threaded through).
    pub(crate) fn rebuild_flat_centroid_tree(&mut self) {
        if let Some(ann) = &self.ann {
            self.flat_centroid_tree = Some(izzydb_storage::node::FlatCentroidTree::build(
                &self.internal_cache,
                ann.config.dim,
                ann.quantizer.num_words(),
            ));
        }
    }

    /// Drop the in-memory centroid graph after a tree-structurally-changing commit
    /// (the persisted sidecar is deleted atomically by the transaction itself).
    /// The graph can be rebuilt with [`Collection::build_centroid_graph`].
    pub(crate) fn invalidate_centroid_graph_if(&mut self, structural_change: bool) {
        if structural_change {
            self.centroid_graph = None;
        }
    }

    /// Build (or rebuild) the optional in-memory centroid graph over leaf centroids taken
    /// from level-1 internal nodes. Returns the number of graph nodes.
    ///
    /// ```text
    /// collection.build_centroid_graph()?;
    /// let hits = collection.search(&q, options.with_centroid_graph(true), None)?;
    /// ```
    pub fn build_centroid_graph(&mut self) -> Result<usize> {
        let Some(ann) = &self.ann else {
            return Err(TreeError::InvalidConfig(
                "collection has no vector index".into(),
            ));
        };
        let dim = ann.config.dim;
        let metric = ann.config.metric;
        let mut items: Vec<(NodeId, Vec<f32>)> = Vec::new();
        for node in self.internal_cache.values() {
            if node.level == 1 {
                for (i, &child) in node.child_ids.iter().enumerate() {
                    items.push((child, node.child_centroid(i, dim).to_vec()));
                }
            }
        }
        items.sort_unstable_by_key(|&(id, _)| id);
        items.dedup_by_key(|(id, _)| *id);
        let leaf_ids: Vec<NodeId> = items.iter().map(|&(id, _)| id).collect();
        let mut flat: Vec<f32> = Vec::with_capacity(items.len() * dim);
        for (_, c) in &items {
            flat.extend_from_slice(c);
        }
        let graph = izzydb_storage::node::CentroidGraph::build(&leaf_ids, &flat, dim, metric, 32, 128);
        let n = graph.len();
        // Persist the compact sidecar so reopening (or a fresh process) can route
        // through the graph without rebuilding it.
        self.storage.put_centroid_graph(&graph)?;
        self.centroid_graph = Some(graph);
        Ok(n)
    }

    pub fn len(&self) -> u64 {
        self.manifest.live_rows
    }

    pub fn is_empty(&self) -> bool {
        self.manifest.live_rows == 0
    }

    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }

    pub fn segment_snapshot(&self) -> Arc<SegmentTableSnapshot> {
        self.storage.segment_snapshot()
    }

    /// Capture the catalog state one query plans and executes against.
    pub(crate) fn plan_context(&self) -> Result<PlanContext<'_>> {
        PlanContext::capture(&self.storage, &self.schema, &self.fts_index)
    }

    fn prepare_optional_vector(&self, embedding: Option<&[f32]>) -> Result<Option<Vec<f32>>> {
        match (embedding, &self.config.vector) {
            (Some(emb), Some(vcfg)) => Ok(Some(prepare_vector(emb, vcfg.dim, vcfg.metric)?)),
            (Some(_), None) => Err(TreeError::InvalidConfig(
                "cannot store vector in a collection without a vector index".into(),
            )),
            (None, _) => Ok(None),
        }
    }

    pub(crate) fn apply_tx_commit(
        &mut self,
        manifest: Manifest,
        ann_meta: Option<AnnMeta>,
        changed_internals: &[NodeId],
        structural_change: bool,
    ) {
        self.manifest = manifest;
        self.ann_meta = ann_meta;
        self.refresh_flat_centroid_tree(changed_internals);
        self.invalidate_centroid_graph_if(structural_change);
    }

    /// Force sealing the current open segment, if one exists and is non-empty.
    pub fn seal(&mut self) -> Result<Option<SegmentId>> {
        let Some(open_seg) = self.manifest.open_segment else {
            return Ok(None);
        };
        let hooks = collect_hooks(self.ann.as_ref(), &self.attr_index, &self.fts_index);
        let mut tx = TxContext::new(
            &self.storage,
            &mut self.internal_cache,
            &mut self.leaf_parent,
            self.manifest.clone(),
            self.ann_meta.clone(),
        );
        self.segments.seal(&mut tx, &self.schema, open_seg, &hooks)?;
        let changed_internals = tx.dirty_internal_ids();
        let structural_change = tx.tree_structure_changed();
        let (manifest, ann_meta) = tx.commit()?;
        self.refresh_flat_centroid_tree(&changed_internals);
        self.invalidate_centroid_graph_if(structural_change);
        self.manifest = manifest;
        self.ann_meta = ann_meta;
        Ok(Some(open_seg))
    }

    /// Start building a whole-column column ingest job on `&self` (any non-FTS attribute).
    pub fn column_ingest(&self) -> ColumnIngestBuilder<'_> {
        ColumnIngestBuilder::new(self)
    }

    /// Atomically publish a staged [`ColumnIngestJob`]: `DocId`s resolve against the
    /// collection as it is at publish time.
    pub fn publish_columns(&mut self, job: ColumnIngestJob) -> Result<ColumnPublishStats> {
        column_ingest::publish_columns_job(self, job)
    }

    /// Point write attribute values onto an existing live document in place via merge
    /// operators (without allocating a new `RowId`).
    pub fn set_columns(&mut self, id: DocId, attrs: Attributes) -> Result<()> {
        column_ingest::apply_point_columns_batch(self, &[(id, attrs)])
    }

    /// Point write column updates onto existing live documents atomically in place.
    pub fn set_columns_batch(&mut self, updates: &[(DocId, Attributes)]) -> Result<()> {
        column_ingest::apply_point_columns_batch(self, updates)
    }

    pub fn verify_invariants(&self) -> Result<CollectionStats> {
        crate::verify::verify_collection_invariants(
            &self.storage,
            &self.internal_cache,
            &self.leaf_parent,
            &self.manifest,
            self.ann_meta.as_ref(),
            &self.config,
            &self.schema,
        )
    }

    #[doc(hidden)]
    /// Evaluate `filter` over sorted candidate `RowId`s through the columnar candidate-batch
    /// matcher without planning or row-store fallback. Returns `None` when the filter is not a
    /// pure columnar scalar predicate. Intended for benchmarks and diagnostics.
    pub fn match_column_filter_candidates(
        &self,
        filter: &Filter,
        rows: &[RowId],
    ) -> Result<Option<Vec<Option<bool>>>> {
        let Some(column_filter) = crate::filter_plan::ColumnFilter::new(&self.schema, filter)
        else {
            return Ok(None);
        };
        let snap = self.segment_snapshot();
        column_filter.match_candidates(
            &self.storage,
            |seg| {
                snap.get(seg).is_some_and(|e| {
                    e.meta.state == izzydb_storage::codec::SegmentState::Sealed
                        && e.meta.flags & izzydb_storage::codec::SEG_FLAG_HAS_COLUMNS != 0
                })
            },
            rows,
        )
    }

    #[doc(hidden)]
    pub fn with_bulk_tx<F>(&mut self, f: F) -> Result<()>
    where
        F: FnOnce(&mut TxContext<'_>, &BulkTxHelper<'_>) -> Result<()>,
    {
        let helper = BulkTxHelper {
            segments: &self.segments,
            schema: &self.schema,
            ann: self.ann.as_ref(),
            attr_index: &self.attr_index,
            fts_index: &self.fts_index,
            ann_meta: self.ann_meta.as_ref(),
            old_internal_ids: self.internal_cache.keys().copied().collect(),
            old_leaf_ids: {
                let mut lids: Vec<NodeId> = self.leaf_parent.keys().copied().collect();
                if let Some(ref cur_meta) = self.ann_meta
                    && cur_meta.root_level == 0
                {
                    lids.push(cur_meta.root_id);
                }
                lids.sort_unstable();
                lids.dedup();
                lids
            },
        };
        let mut tx = TxContext::new(
            &self.storage,
            &mut self.internal_cache,
            &mut self.leaf_parent,
            self.manifest.clone(),
            self.ann_meta.clone(),
        );
        f(&mut tx, &helper)?;
        let changed_internals = tx.dirty_internal_ids();
        let structural_change = tx.tree_structure_changed();
        let (manifest, ann_meta) = tx.commit()?;
        self.refresh_flat_centroid_tree(&changed_internals);
        self.invalidate_centroid_graph_if(structural_change);
        self.manifest = manifest;
        self.ann_meta = ann_meta;
        Ok(())
    }
}
