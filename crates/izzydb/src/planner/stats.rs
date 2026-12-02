//! What actually happened while a plan ran.

use crate::filter_plan::{FilterPlanTrace, FilteredSearchRegime};

/// Estimated and actual row counts of one executed filter node.
///
/// ```text
/// NodeRows { node: "Eq(\"tenant\", Uint(7))", estimated: 412, actual: 412 }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeRows {
    /// The predicate the node answers.
    pub node: String,
    /// The planner's estimate.
    pub estimated: u64,
    /// Rows the node produced. For a lazy node this is the size of its seed.
    pub actual: u64,
}

/// Execution counters collected while a plan runs.
///
/// Every query fills one; [`crate::QueryTrace`] returns it alongside the plan. The
/// estimate-versus-actual pairs in `nodes` are collected only for traced queries, because
/// formatting their labels would cost more than the queries they describe.
///
/// ```text
/// let (_, trace) = collection.run_with_trace(&QueryRequest::filter(&filter))?;
/// for node in &trace.stats.nodes {
///     println!("{} est={} actual={}", node.node, node.estimated, node.actual);
/// }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecStats {
    /// Estimated and actual rows per executed filter node (traced queries only).
    pub nodes: Vec<NodeRows>,
    /// Planner estimate for the query's filter, or its actual size once materialized.
    pub estimated_cardinality: u64,
    /// Estimates above this are evaluated lazily.
    pub materialize_limit: u64,
    /// Rows in the materialized filter, or in the seed of a lazy one.
    pub materialized_rows: Option<u64>,
    /// Whether the filter left a residual predicate.
    pub is_lazy: bool,
    /// Whether that residual had a materialized seed.
    pub has_seed: bool,
    /// Range zone-map checks performed.
    pub range_zones_checked: usize,
    /// Range checks the zone maps excluded.
    pub range_segments_pruned: usize,
    /// Segments visited after zone pruning.
    pub range_segments_visited: usize,
    /// Segments answered by the bit-sliced index.
    pub bsi_segments_evaluated: usize,
    /// Vector search regime that ran.
    pub regime: Option<FilteredSearchRegime>,
    /// Facet strategies that ran, in order.
    pub facet_strategies: Vec<&'static str>,
    /// Grouped-aggregation or grouped-search strategy that ran.
    pub group_strategy: Option<&'static str>,
    /// Candidate expansion rounds a grouped search ran after its first.
    pub group_expansion_rounds: usize,
    /// Candidate hits a grouped search read group keys for.
    pub group_candidates_scanned: u64,
    /// Whether to collect `nodes`.
    pub(crate) detailed: bool,
}

impl ExecStats {
    /// Counters that also collect per-node row counts.
    pub(crate) fn detailed() -> Self {
        Self {
            detailed: true,
            ..Self::default()
        }
    }

    /// The filtered-search view of these counters.
    pub(crate) fn filter_trace(&self) -> FilterPlanTrace {
        FilterPlanTrace {
            estimated_cardinality: self.estimated_cardinality,
            materialize_limit: self.materialize_limit,
            materialized_rows: self.materialized_rows,
            is_lazy: self.is_lazy,
            has_seed: self.has_seed,
            range_zones_checked: self.range_zones_checked,
            range_segments_pruned: self.range_segments_pruned,
            range_segments_visited: self.range_segments_visited,
            bsi_segments_evaluated: self.bsi_segments_evaluated,
            regime: self.regime,
        }
    }
}
