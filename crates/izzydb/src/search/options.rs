//! Search options.

/// Parameters controlling quantized vector search, optional full-vector reranking, and filtered expansion.
///
/// Passed to `Collection::search` and its variants. `new` gives defaults suited to most
/// workloads; the `with_*` builders tune recall against latency.
///
/// ```text
/// let opts = SearchOptions::new(10, 16)      // top-10, beam 16 per tree level
///     .with_rerank(200)                      // rerank 200 RaBitQ candidates exactly
///     .with_descent_gap_scale(0.5);          // filtered traversal expansion bias
/// let hits = collection.search(&query, opts, Some(&filter))?;
/// ```
#[derive(Debug, Clone, Copy)]
pub struct SearchOptions {
    /// Number of results to return.
    pub k: usize,
    /// Number of nodes kept per tree level during descent (and minimum leaves probed).
    pub beam_width: usize,
    /// When set, rescore this many quantized candidates with full-precision vectors.
    pub rerank_candidates: Option<usize>,
    /// Materialized filtered sets with `<= exact_scan_threshold` vector rows use exact scan.
    pub exact_scan_threshold: usize,
    /// Maximum number of leaves probed during filtered dynamic expansion (defaults to `beam_width * 16`).
    pub max_expanded_leaves: Option<usize>,
    /// Use in-memory leaf/internal value summaries to prune subtrees before I/O.
    ///
    /// Off by default: it helps correlated attributes but costs more than it saves on
    /// uncorrelated ones. Enable for tenant/category/timestamp-style clustered schemas.
    pub summary_pruning: bool,
    /// Weight of the per-query parent-to-child distance gap in filtered traversal.
    ///
    /// Filtered search (`MaskedTraversal` / `PostFilter`) keeps unexpanded internal nodes and
    /// queued leaves in one best-first frontier. An internal node's centroid averages its
    /// children, so its raw distance understates the distance to its best leaf. The traversal
    /// adds `descent_gap_scale × (observed mean gap)` before comparing it with leaves. `0.0`
    /// compares raw distances (most expansion, slowest); `1.0` uses the full observed gap
    /// (fewest expansions, fastest, slightly lower recall on broad filters). Defaults to `0.5`.
    pub descent_gap_scale: f32,
}

impl SearchOptions {
    pub fn new(k: usize, beam_width: usize) -> Self {
        Self {
            k,
            beam_width,
            rerank_candidates: None,
            exact_scan_threshold: 4_096,
            max_expanded_leaves: None,
            summary_pruning: false,
            descent_gap_scale: 0.5,
        }
    }

    pub fn with_rerank(mut self, rerank_candidates: usize) -> Self {
        self.rerank_candidates = Some(rerank_candidates);
        self
    }

    pub fn with_exact_scan_threshold(mut self, threshold: usize) -> Self {
        self.exact_scan_threshold = threshold;
        self
    }

    pub fn with_max_expanded_leaves(mut self, max_leaves: usize) -> Self {
        self.max_expanded_leaves = Some(max_leaves);
        self
    }

    /// Enable summary-based subtree pruning for correlated attributes.
    pub fn with_summary_pruning(mut self, enabled: bool) -> Self {
        self.summary_pruning = enabled;
        self
    }

    /// Set how strongly filtered traversal discounts internal-node centroid distances; see
    /// [`SearchOptions::descent_gap_scale`]. Negative or non-finite values are treated as `0.0`.
    pub fn with_descent_gap_scale(mut self, scale: f32) -> Self {
        self.descent_gap_scale = scale;
        self
    }
}
