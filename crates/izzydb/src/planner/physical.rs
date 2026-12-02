//! Physical plan types. A plan is plain data: executors run it and make no strategy choices.

use std::sync::Arc;

use izzydb_core::config::AttrId;
use izzydb_core::filter::{Filter, FtsPredicateKind, TokenQuery};
use izzydb_core::group_by::{AggregateScope, GroupNullPolicy};
use izzydb_core::rowset::RowSet;
use roaring::RoaringBitmap;

use super::context::SegmentClassId;
use super::keys::EncodedRange;
use crate::filter_plan::LeafAttrFilter;

/// A source of candidate rows (a population), planned but not executed.
///
/// `Residual` only appears at the root of a filter's source: residuals below an `And` are
/// hoisted, so everything under it is answerable from postings.
///
/// ```text
/// Residual {
///     input: Postings { attr: "tenant", est: 412 },
///     residual: ResidualPlan { filter: Lt("price", 90.0), eval: [RowView, ColumnBlocks] },
/// }
/// ```
#[derive(Debug, Clone)]
pub(crate) enum RowSource {
    /// Every live row.
    AllLive,
    /// No rows.
    Empty,
    /// Union of value-major postings for `keys` (`Eq` / `In` / `Contains` / null tests).
    Postings {
        filter: Filter,
        attr: AttrId,
        keys: Vec<Vec<u8>>,
        /// Also match rows with no value for `attr`.
        include_missing: bool,
        est: u64,
    },
    /// Zone-pruned range; the access path is chosen per segment class.
    Range {
        filter: Filter,
        range: EncodedRange,
        access: RangeAccessPlan,
        est: u64,
    },
    /// A full-text predicate evaluated over FTS postings.
    Fts {
        filter: Filter,
        kind: FtsPredicateKind,
        attr: String,
        query: TokenQuery,
        last_as_prefix: bool,
        est: u64,
    },
    /// Rows in every child, evaluated in order with early exit on an empty intersection.
    Intersect { est: u64, children: Vec<RowSource> },
    /// Rows in any child.
    Union { est: u64, children: Vec<RowSource> },
    /// `AllLive \ inner`.
    Complement { est: u64, inner: Box<RowSource> },
    /// Rows of `input` that pass `residual`, evaluated row-at-a-time or by column block.
    Residual {
        input: Box<RowSource>,
        residual: ResidualPlan,
        est: u64,
    },
    /// The query's filter. It is executed at most once per query, so a hybrid query's two
    /// legs share one materialization.
    Filter(Arc<RowSource>),
    /// The rows the enclosing [`PlanNode::Adaptive`] already produced.
    Input,
    /// The inner source with any residual applied.
    Materialize(Box<RowSource>),
    /// Rows the query computed before planning this node, such as full-text matches.
    Given {
        rows: Arc<RowSet>,
        what: &'static str,
    },
}

impl RowSource {
    /// Whether executing this source reads no postings or rows.
    pub(crate) fn is_free(&self) -> bool {
        match self {
            Self::AllLive | Self::Empty => true,
            Self::Residual { input, .. } => matches!(**input, Self::AllLive),
            _ => false,
        }
    }
}

/// How one range predicate is read from the segments of a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeAccess {
    /// Bit-sliced index planes; a segment without planes falls back to postings.
    Bsi,
    /// Value-major posting union.
    Postings,
    /// Zone maps exclude every segment of the class.
    ZonePruned,
}

/// Zone pruning and per-class access paths of one range predicate.
///
/// ```text
/// RangeAccessPlan { eligible: {0..=140}, checked: 153, pruned: 12,
///                   by_class: [Postings, Bsi] }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct RangeAccessPlan {
    /// Visible segments whose zone map overlaps the range.
    pub eligible: RoaringBitmap,
    /// Visible segments whose zone map was checked.
    pub checked: u32,
    /// Visible segments the zone maps excluded.
    pub pruned: u32,
    /// Access path per [`SegmentClassId`].
    pub by_class: Vec<RangeAccess>,
}

/// How a residual predicate is evaluated for the segments of one class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidualEval {
    /// Value-major posting membership probe (vector post-filter only).
    PostingMembership,
    /// `cf_columns` block evaluation (sealed, columnized, scalar-only).
    ColumnBlocks,
    /// Detached + inline mixed batch.
    MixedDetached,
    /// `cf_rows` + `RowView::matches_filter`.
    RowView,
}

/// A predicate checked against candidate rows, with its evaluator per segment class.
///
/// ```text
/// ResidualPlan { filter: Lt("price", 90.0), eval: [RowView /* open */, ColumnBlocks] }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct ResidualPlan {
    /// The predicate.
    pub filter: Filter,
    /// Evaluator per [`SegmentClassId`].
    pub eval: Vec<ResidualEval>,
}

impl ResidualPlan {
    /// Whether the class's segments are verified from `cf_columns`.
    #[inline]
    pub(crate) fn uses_columns(&self, class: Option<SegmentClassId>) -> bool {
        class.is_some_and(|c| self.eval.get(c) == Some(&ResidualEval::ColumnBlocks))
    }
}

/// How vector search over a filtered population estimates its selectivity.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Selectivity {
    /// Known when planning.
    Fixed(f64),
    /// The materialized population's size over the indexed vectors.
    Population,
    /// A lazy filter's estimate, tightened by the size of its seed.
    LazyEstimate,
}

/// What restricts a masked tree traversal.
#[derive(Debug, Clone)]
pub(crate) enum TraversalMask {
    /// A materialized population.
    Rows(RowSource),
    /// A predicate compiled over the columns colocated in ANN leaves.
    Leaf(Arc<LeafAttrFilter>),
}

/// What checks the candidates of a post-filtered traversal.
#[derive(Debug, Clone)]
pub(crate) enum Verifier {
    /// The seed rows alone decide membership.
    SeedOnly,
    /// A predicate compiled over leaf-colocated columns.
    Leaf(Arc<LeafAttrFilter>),
    /// A residual predicate over each candidate row.
    Residual(Box<ResidualPlan>),
}

/// A vector search strategy.
#[derive(Debug, Clone)]
pub(crate) enum VectorPlan {
    /// Plain ANN beam search.
    Unfiltered,
    /// Exact distances over the whole population.
    ExactScan { population: RowSource },
    /// RaBitQ code scan over the population, then exact rerank. Falls through to the next
    /// [`Arm`] when the collection has no global-mean RaBitQ codes.
    RabitqScan {
        population: RowSource,
        rerank: Option<usize>,
    },
    /// Tree traversal that scores only matching slots.
    MaskedTraversal {
        mask: TraversalMask,
        selectivity: Selectivity,
        summary_pruning: bool,
    },
    /// Tree traversal whose candidates are verified afterwards.
    PostFilter {
        seed: Option<RowSource>,
        verifier: Verifier,
        selectivity: Selectivity,
    },
}

/// An `ORDER BY` strategy.
#[derive(Debug, Clone)]
pub(crate) enum OrderPlan {
    /// Read the sort keys of every matching row and sort them.
    InMemorySort { population: RowSource },
    /// Walk attribute postings in key order until `top_k` rows are found.
    StreamPostings { population: RowSource },
}

/// A strategy for one facet group (the facets sharing an effective filter).
#[derive(Debug, Clone)]
pub(crate) enum FacetGroupPlan {
    /// Live global value counts.
    Global,
    /// Read the facet attributes of each row forward.
    ForwardDocs { population: RowSource },
    /// Global counts minus a forward pass over the excluded rows.
    Complement { inner: RowSource },
    /// Intersect each value's postings with the population.
    PostingIntersect {
        population: RowSource,
        /// Whether the filter has a complement or null test (reported in the strategy name).
        views: bool,
    },
}

impl FacetGroupPlan {
    /// Strategy name reported in query traces.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::ForwardDocs { .. } => "docs",
            Self::Complement { .. } => "complement",
            Self::PostingIntersect { views: true, .. } => "leaf_masks_views",
            Self::PostingIntersect { views: false, .. } => "leaf_masks_no_views",
        }
    }
}

/// A strategy for standalone grouped aggregation (`Collection::group_by`).
///
/// ```text
/// GroupAggPlan::PostingIntersect { population: RowSource::Input }
/// ```
#[derive(Debug, Clone)]
pub(crate) enum GroupAggPlan {
    /// Live global value counts (`default[0x06]`); no rows are read.
    GlobalCounts,
    /// Intersect each value's postings with the population (counts only).
    PostingIntersect { population: RowSource },
    /// Stream the population in `RowId` order and fold every row into a hash table.
    HashAggregate { population: RowSource },
}

impl GroupAggPlan {
    /// Strategy name reported in query traces.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::GlobalCounts => "global_counts",
            Self::PostingIntersect { .. } => "posting_intersect",
            Self::HashAggregate { .. } => "hash_aggregate",
        }
    }
}

/// How a grouped search turns a ranked candidate list into groups.
///
/// ```text
/// GroupByStrategy::Stream { aligned: false }
/// GroupByStrategy::Exact { oversample: 4.0 }
/// GroupByStrategy::Oversample { factor: 4.0, max_rounds: 3 }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GroupByStrategy {
    /// The inner query yields its ranking in order (`ORDER BY`, a monotone `RankBy`), so it is
    /// read once and stops the moment the groups are complete. Exact.
    Stream {
        /// Whether the group key is the primary sort key, so each value of it is one whole
        /// group and no group key is read.
        aligned: bool,
    },
    /// The inner query is exact, so the candidate prefix doubles from `max_groups * group_size
    /// * oversample` until the groups are provably complete.
    Exact {
        /// Initial candidate multiplier.
        oversample: f32,
    },
    /// The inner query is approximate (ANN or fused): oversample, then expand a bounded number
    /// of rounds while groups are missing. An exact inner regime (`ExactScan`) keeps expanding
    /// until complete.
    Oversample {
        /// Initial candidate multiplier.
        factor: f32,
        /// Expansion rounds allowed after the first.
        max_rounds: usize,
    },
}

/// What a [`PlanNode::GroupBy`] groups by and how many it keeps.
///
/// ```text
/// GroupByPlan { attrs: ["doc_id"], max_groups: 10, group_size: 3,
///               null_policy: Group, strategy: Oversample { factor: 4.0, max_rounds: 3 } }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct GroupByPlan {
    /// Group key attributes.
    pub attrs: Vec<String>,
    /// Groups returned.
    pub max_groups: usize,
    /// Hits kept per group.
    pub group_size: usize,
    /// Handling of null-keyed documents.
    pub null_policy: GroupNullPolicy,
    /// How candidates are expanded.
    pub strategy: GroupByStrategy,
}

/// Per-group aggregations attached to a grouped search.
///
/// ```text
/// GroupAggAttach { scope: MatchedPopulation, aggregates: ["count", "avg(price)"], key_filter: true }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct GroupAggAttach {
    /// Rows the aggregations cover.
    pub scope: AggregateScope,
    /// Aliases of the aggregations, in request order.
    pub aggregates: Vec<String>,
    /// Whether the population is narrowed to the winning keys with a key filter (every key
    /// attribute is filterable) rather than scanned in full.
    pub key_filter: bool,
}

/// How a `Filter` leaf of a rank expression is scored.
#[derive(Debug, Clone)]
pub(crate) enum LeafResolution {
    /// The filter matches nothing (`0`) or everything (`1`).
    Const(f32),
    /// Materialize the source; keep it as a set when it has at most `max_rows` rows,
    /// otherwise evaluate the filter per row.
    RowSet {
        source: Box<RowSource>,
        max_rows: u64,
    },
    /// Evaluate the filter against each scored row.
    PerRow,
}

/// When an adaptive arm applies to the actual size of a population.
///
/// ```text
/// // The RaBitQ scan: at most 200,000 rows that are at most 1.5% of the vectors.
/// SizeRule { max_rows: 200_000, max_selectivity: Some((0.015, num_vectors)) }
/// ```
#[derive(Debug, Clone, Copy)]
pub(crate) struct SizeRule {
    /// Largest row count the arm accepts.
    pub max_rows: u64,
    /// Largest selectivity the arm accepts, as `(max, indexed vectors)`.
    pub max_selectivity: Option<(f64, u64)>,
}

impl SizeRule {
    /// A rule on the row count alone.
    pub(crate) fn rows(max_rows: u64) -> Self {
        Self {
            max_rows,
            max_selectivity: None,
        }
    }

    /// Whether a population of `rows` rows fits this arm.
    pub(crate) fn matches(&self, rows: u64) -> bool {
        rows <= self.max_rows
            && self.max_selectivity.is_none_or(|(max, num_vectors)| {
                (rows as f64 / num_vectors.max(1) as f64).clamp(1e-6, 1.0) <= max
            })
    }
}

/// One size-guarded alternative of a [`PlanNode::Adaptive`]. Arms are tried in order.
///
/// ```text
/// Arm { rule: SizeRule::rows(4_096), plan: PlanNode::Vector(VectorPlan::ExactScan { .. }) }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct Arm {
    /// When the arm applies.
    pub rule: SizeRule,
    /// The plan to run.
    pub plan: PlanNode,
}

/// A query-level plan.
#[derive(Debug, Clone)]
pub(crate) enum PlanNode {
    /// No results.
    Empty,
    Vector(VectorPlan),
    /// MAXSCORE with an optional row mask and per-row post-filter.
    Lexical {
        mask: Option<RowSource>,
        post_filter: Option<ResidualPlan>,
    },
    /// MAXSCORE over the lexical factor with exact per-row rescoring.
    Rescored {
        lexical: Box<PlanNode>,
        filter_leaves: Vec<(Filter, LeafResolution)>,
    },
    /// Exact scoring over every row that can score above zero.
    RankGeneral {
        filter: Option<RowSource>,
        filter_leaves: Vec<(Filter, LeafResolution)>,
    },
    /// Stream one attribute in score order and stop at the top-k boundary.
    MonotoneStream {
        attr: String,
        descending: bool,
        population: RowSource,
    },
    OrderBy(OrderPlan),
    FacetGroup(FacetGroupPlan),
    /// Standalone grouped aggregation.
    GroupAgg(GroupAggPlan),
    /// Collapse the ranked hits of `inner` into groups, optionally with attached aggregations.
    GroupBy {
        inner: Box<PlanNode>,
        group: GroupByPlan,
        aggregates: Option<GroupAggAttach>,
    },
    /// One plan per facet group, labelled by the facets it computes.
    Facets(Vec<(String, PlanNode)>),
    /// Vector and lexical legs fused by reciprocal rank.
    Hybrid {
        shared_filter: Option<RowSource>,
        vector: Box<PlanNode>,
        lexical: Box<PlanNode>,
    },
    /// Runtime switch: produce `source`, then run the first arm whose rule accepts its size.
    ///
    /// A lazy source is sized by its seed, and a lazy source without a seed runs
    /// `otherwise`. When `source` turns out to be every live row, `on_all` runs if present;
    /// if not, the full set is sized like any other. An empty source runs `on_empty`, or
    /// yields no results when there is none.
    Adaptive {
        source: RowSource,
        arms: Vec<Arm>,
        otherwise: Box<PlanNode>,
        on_all: Option<Box<PlanNode>>,
        on_empty: Option<Box<PlanNode>>,
    },
}
