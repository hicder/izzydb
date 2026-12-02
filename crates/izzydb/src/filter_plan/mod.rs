//! Row-source execution: posting loads, the bit-sliced index, columnar and row-store residual
//! evaluation, and leaf-colocated predicates.
//!
//! Nothing here chooses a strategy. The query planner (`planner`) decides which of these paths a query
//! takes; this module runs them.

mod adaptive;
mod columnar;
mod exec;
mod leaf;
mod postings;

pub(crate) use adaptive::{Resolved, produce, resolve_adaptive};
pub(crate) use columnar::{ColumnFilter, filter_is_columnar_scalar_only};
pub(crate) use exec::{
    RowOutcome, exec_row_source, materialize, materialize_residual,
};
pub(crate) use leaf::LeafAttrFilter;

/// Search regime selected for a vector query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilteredSearchRegime {
    Unfiltered,
    Empty,
    ExactScan,
    RabitqScan,
    MaskedTraversal,
    PostFilter,
}

/// Filter diagnostics of one vector search or filter resolution.
///
/// This is a view of [`crate::QueryTrace`]'s counters, returned by
/// [`crate::Collection::search_with_trace`] and
/// [`crate::Collection::resolve_filter_doc_ids_with_trace`].
///
/// ```text
/// FilterPlanTrace { estimated_cardinality: 412, materialized_rows: Some(412),
///                   regime: Some(ExactScan), .. }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilterPlanTrace {
    /// Planner cardinality estimate for the whole filter.
    pub estimated_cardinality: u64,
    /// Materialization limit used to choose between exact and lazy plans.
    pub materialize_limit: u64,
    /// Number of rows in the chosen materialized plan or lazy seed.
    pub materialized_rows: Option<u64>,
    /// Whether the chosen plan evaluates a residual predicate lazily.
    pub is_lazy: bool,
    /// Whether the lazy plan has a materialized seed row set.
    pub has_seed: bool,
    /// Number of range zone-map checks performed.
    pub range_zones_checked: usize,
    /// Number of range checks pruned by zone maps.
    pub range_segments_pruned: usize,
    /// Number of segments still visited after zone-map pruning.
    pub range_segments_visited: usize,
    /// Number of segments evaluated through the bit-sliced index.
    pub bsi_segments_evaluated: usize,
    /// Search regime finally selected.
    pub regime: Option<FilteredSearchRegime>,
}
