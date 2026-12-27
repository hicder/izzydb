//! Segmented storage engine with global ANN, inverted attribute filters, and Block-Max MAXSCORE FTS.

pub use izzydb_core::{
    config, error, facet as facet_types, filter, group_by as group_by_types, kmeans, metric, rank,
    rowset, schema,
};
pub use izzydb_fts as fts;
pub use izzydb_rabitq as rabitq;
pub use izzydb_storage::bsi as bsi_codec;
pub use izzydb_storage::leaf_attrs;
pub use izzydb_storage::{codec, node, storage};

/// High-level `Collection` coordinating segments and secondary indexes.
pub mod collection;
/// Segment store, row allocation, sealing, and `RowId -> DocId` resolution.
pub mod segments;

/// Batched `RowId`-sorted attribute readers (row store and `cf_columns`).
pub(crate) mod attr_reader;
/// Per-segment inverted attribute index.
pub mod attr_index;
/// Seal-time per-segment bit-sliced index construction (`cf_records 0x02`).
pub(crate) mod bsi;
/// Seal-time and maintenance transposition into `cf_columns`.
pub(crate) mod columns;
/// Segment compaction, forwarding remap, and orphan retirement.
pub mod compaction;
/// Whole-column ingest and in-place point updates via RocksDB merge operators.
pub mod column_ingest;
/// Exact faceting engine over `RowSet` populations and global counts.
pub mod facet;
/// Row-source execution: postings, bit-sliced index, and residual evaluation.
pub mod filter_plan;
/// Grouped search (result collapsing) and standalone grouped aggregation.
pub mod group_by;
/// Full-text inverted index and Block-Max MAXSCORE engine.
pub mod fts_index;
/// Query planner: physical plans, cardinality estimates, and `explain`.
pub(crate) mod planner;
/// SPFresh LIRE boundary-vector reassignment.
pub mod lire;
/// Attribute-ordered top-k (`ORDER BY`) query execution.
pub mod order_by;
/// Generalized `RankBy` scoring and boost/decay evaluation.
pub mod rank_eval;
/// Beam-search traversal, RaBitQ scanning, and exact reranking.
pub mod search;
/// SIMD distance and RaBitQ leaf-scoring re-exports.
pub mod simd;
/// Global ANN clustering tree over `RowId`s.
pub mod tree;
/// Exhaustive storage-format invariant verifier.
pub mod verify;

pub use attr_index::AttributeIndex;
pub use collection::{
    Collection, Document, DocumentPatch, HybridSearchOptions, HybridSearchResult, SearchResult,
};
pub use compaction::{CompactionHookStage, CompactionOptions, CompactionPolicy, CompactionStats};
pub use column_ingest::{
    ColumnBuildStats, ColumnDuplicatePolicy, ColumnIngestBuilder, ColumnIngestJob,
    ColumnPublishStats, ColumnWriteMode,
};
#[doc(hidden)]
pub use columns::set_force_column_row_fallback;
pub use filter_plan::{FilterPlanTrace, FilteredSearchRegime};
pub use planner::{ExecStats, NodeRows, QueryOutput, QueryPlanReport, QueryRequest, QueryTrace};
pub use fts_index::{FtsIndex, LivenessMaskProvider};
pub use config::{
    AttrId, DEFAULT_SEAL_ROWS, DistanceMetric, DocId, LocalId, MAX_SEGMENT_ROWS, NodeId,
    ROW_BLOCK_SIZE, RowBlock, RowId, SegmentConfig, SegmentId, SkipChunk, TermId, TreeConfig,
    VectorStorageDtype, leaf_replica_cap, select_secondary_leaves,
};
pub use error::{Result, TreeError};
pub use facet::{
    FacetBucket, FacetFilterMode, FacetKind, FacetRange, FacetResult, FacetResults, FacetSort,
    FacetSpec, FacetedSearchResponse, HistogramBucket, HistogramFacetResult, HybridFacetScope,
    RangeBucket, RangeFacetResult, StatsFacetResult, TermFacetResult, VectorFacetScope,
};
pub use filter::{Filter, FtsPredicateKind, TokenQuery};
pub use group_by::{
    AggregateGroup, AggregateKind, AggregateScope, AggregateSpec, AggregateValue, GroupAggregateSpec,
    GroupBySpec, GroupNullPolicy, GroupSort, GroupedAggregateResponse, GroupedSearchResponse,
    SearchGroup, cmp_aggregate_value,
};
pub use izzydb_fts::Bm25Result;
pub use rank::{
    Bm25Overrides, DecayMode, NullsOrder, OrderBySpec, OrderedResult, RankBy, SortDirection,
};
pub use rowset::{Liveness, RowSet};
pub use schema::{
    AttributeConfig, AttributeType, AttributeValue, Attributes, CollectionConfig, CollectionSchema,
    FullTextSearchConfig, Language, ScalarValue, Tokenizer,
};
pub use search::{
    AnnSearchProfile, SearchOptions, auto_nprobe, internal_beam_for, routing_rerank_cap_for,
};
pub use tree::{
    AnnIndex, ClusteringTree, MaintenanceOptions, MaintenanceStats, VacuumBudget, VacuumStats,
};

/// Summary statistics for the ANN clustering tree (Phase 3 / 11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeStats {
    pub num_vectors: u64,
    pub stale_rows: u64,
    pub root_id: NodeId,
    pub root_level: u8,
    pub total_nodes: usize,
    pub internal_nodes: usize,
    pub leaf_nodes: usize,
    pub min_leaf_entries: usize,
    pub max_leaf_entries: usize,
    pub min_internal_fanout: usize,
    pub max_internal_fanout: usize,
}

/// Summary statistics collected by [`Collection::verify_invariants`] (Phase 11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectionStats {
    pub tree: Option<TreeStats>,
    pub num_docs: usize,
    pub num_segments: usize,
    pub num_posting_bitmaps: usize,
    pub num_fts_docs: usize,
    pub num_fts_terms: usize,
    pub num_fts_postings: usize,
    pub num_fts_positions: usize,
}
