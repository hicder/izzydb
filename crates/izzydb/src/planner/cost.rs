//! Planner thresholds.

use crate::SearchOptions;

/// Every planner threshold in one place.
///
/// The defaults are the cutoffs the query paths were tuned with. [`CostParams::for_search`]
/// applies the per-query [`SearchOptions`] overrides.
///
/// ```text
/// CostParams { exact_scan_max: 4_096, rabitq_scan_max: 200_000, rabitq_scan_max_sel: 0.015,
///              masked_max_sel: 0.5, materialize_min: 65_536, materialize_div: 8,
///              bsi_min_distinct: 1_024, facet_forward_max: 2_048, order_in_memory_max: 8_192,
///              rank_rowset_max: 1 << 20, group_forward_max: 2_048,
///              group_oversample_factor: 4.0, group_max_expansion_rounds: 3 }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CostParams {
    /// Largest filtered population that vector search scans with exact distances.
    pub exact_scan_max: usize,
    /// Largest filtered population that vector search brute-forces over RaBitQ codes. The
    /// RaBitQ scan is disabled unless this exceeds `exact_scan_max`.
    pub rabitq_scan_max: usize,
    /// Largest selectivity (matching rows over indexed vectors) eligible for the RaBitQ scan.
    pub rabitq_scan_max_sel: f64,
    /// Largest selectivity that uses masked tree traversal; broader filters post-filter.
    pub masked_max_sel: f64,
    /// Floor of the materialization limit: predicates estimated at or below it load postings.
    pub materialize_min: u64,
    /// The materialization limit also grows to `live_rows / materialize_div`.
    pub materialize_div: u64,
    /// Fewest distinct values a range must span before bit-sliced plane reads are chosen over
    /// a value-major posting union.
    pub bsi_min_distinct: usize,
    /// Largest facet population read forward row by row.
    pub facet_forward_max: usize,
    /// Largest `ORDER BY` population sorted in memory instead of streaming attribute postings.
    pub order_in_memory_max: u64,
    /// Largest materialized set a rank filter leaf keeps; larger leaves are evaluated per row.
    pub rank_rowset_max: u64,
    /// Largest grouped-aggregation population hashed row by row instead of intersected with
    /// each value's postings.
    pub group_forward_max: usize,
    /// Default candidate multiplier of approximate grouped search.
    pub group_oversample_factor: f32,
    /// Expansion rounds approximate grouped search may add while groups are missing.
    pub group_max_expansion_rounds: usize,
}

impl CostParams {
    /// Default thresholds.
    pub(crate) const DEFAULT: Self = Self {
        exact_scan_max: 4_096,
        rabitq_scan_max: 200_000,
        rabitq_scan_max_sel: 0.015,
        masked_max_sel: 0.5,
        materialize_min: 65_536,
        materialize_div: 8,
        bsi_min_distinct: 1_024,
        facet_forward_max: 2_048,
        order_in_memory_max: 8_192,
        rank_rowset_max: 1 << 20,
        group_forward_max: 2_048,
        group_oversample_factor: 4.0,
        group_max_expansion_rounds: 3,
    };

    /// Defaults with the vector-regime thresholds pinned by `opts`.
    pub(crate) fn for_search(opts: &SearchOptions) -> Self {
        Self {
            exact_scan_max: opts.exact_scan_threshold,
            rabitq_scan_max: opts.rabitq_scan_threshold,
            rabitq_scan_max_sel: opts.rabitq_scan_max_selectivity,
            ..Self::DEFAULT
        }
    }

    /// Largest estimate for which a predicate is materialized from postings.
    #[inline]
    pub(crate) fn materialize_limit(&self, live_rows: u64) -> u64 {
        self.materialize_min.max(live_rows / self.materialize_div)
    }
}
