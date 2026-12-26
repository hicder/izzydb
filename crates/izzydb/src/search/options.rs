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
    /// Multiplier over the per-level keep width for exact `f32` re-scoring of RaBitQ-scored
    /// internal-node children during tree traversal (`L2Squared` and `Cosine`).
    ///
    /// Scoring children first with compact L3-resident RaBitQ codes and only reading `f32`
    /// centroids for the top candidates cuts centroid memory traffic while preserving exact
    /// frontier ordering. Exact-ordering gains saturate at `2.0`; defaults to `2.0` (down from
    /// the legacy `12.0`). See also [`SearchOptions::routing_probe_expand_max_extra`].
    pub routing_probe_expand: f32,
    /// Explicit leaf probe budget. When `None`, resolution falls back to `beam_width`
    /// (backwards compatibility) or to [`auto_nprobe`](auto_nprobe) when
    /// `auto_nprobe_enabled` is set (see [`SearchOptions::auto`]).
    pub nprobe: Option<usize>,
    /// Fraction of `nprobe` used as the intermediate-level routing beam width.
    ///
    /// Resolved internal beam is `max(floor(nprobe * centroid_beam_scale), min(nprobe, 80),
    /// ceil(nprobe / avg_internal_fanout))`, capped at `nprobe`. Defaults to `0.5`.
    pub centroid_beam_scale: f32,
    /// Additive cap on exact centroid re-scoring per level on top of the level keep width:
    /// `rerank_cap = min(ceil(level_keep * routing_probe_expand), level_keep + max_extra)`.
    /// Defaults to `256`.
    pub routing_probe_expand_max_extra: usize,
    /// Resolve `nprobe` from `auto_nprobe(nlist)` at query time (set by [`SearchOptions::auto`]).
    pub auto_nprobe_enabled: bool,
    /// SPANN-style centroid distance cutoff: after sorting the top-`nprobe` leaves by exact
    /// centroid distance, drop leaves at index `>= max(16, nprobe / 16)` whose distance exceeds
    /// `(1 + eps) * d_0` (non-negative metrics). `None` disables dynamic pruning.
    pub centroid_prune_eps: Option<f32>,
    /// Probe leaves in progressive waves and stop early once the top-`target` heap has not
    /// improved for `adaptive_probing_patience` times the last-improving leaf index.
    pub adaptive_probing: bool,
    /// Patience multiplier for adaptive probing (see `adaptive_probing`). Defaults to `8.0`.
    pub adaptive_probing_patience: f32,
    /// Route leaves through the in-memory centroid graph (`CentroidGraph`) when one has been
    /// built for this collection; falls back to tree traversal otherwise.
    pub use_centroid_graph: bool,
    /// Maximum materialized filter cardinality for which Phase 4 brute-force scans global-mean
    /// sealed `cf_rabitq_codes` (together with [`SearchOptions::rabitq_scan_max_selectivity`])
    /// before falling back to ANN traversal. Defaults to `200_000`.
    pub rabitq_scan_threshold: usize,
    /// Maximum fraction of collection vectors (`0.0..=1.0`) eligible for Phase 4 brute-force
    /// `cf_rabitq_codes` scanning. Defaults to `0.015`.
    pub rabitq_scan_max_selectivity: f64,
}

/// Opt-in per-query stage timings and counters for unfiltered ANN search.
///
/// Filled only by [`Collection::search_with_ann_profile`](crate::Collection::search_with_ann_profile);
/// the production [`Collection::search`](crate::Collection::search) path passes no profile and
/// collects none of this. Timings are nanoseconds accumulated across the stages of one query
/// (routing includes centroid pruning; identical tree fallback re-routing after a stale
/// centroid graph is added to `routing_ns` too). Filtered searches do not populate the
/// ANN stage fields.
///
/// ```text
/// let mut profile = AnnSearchProfile::default();
/// let hits = collection.search_with_ann_profile(&q, opts, None, &mut profile)?;
/// eprintln!("routing {} ns, leaves probed {}", profile.routing_ns, profile.leaves_probed);
/// ```
#[derive(Debug, Clone, Default)]
pub struct AnnSearchProfile {
    /// Nanoseconds spent selecting leaves (tree traversal or centroid-graph search, plus pruning).
    pub routing_ns: u64,
    /// Nanoseconds spent fetching leaf blobs (`multi_get_leaf_nodes_pinned`).
    pub leaf_io_ns: u64,
    /// Nanoseconds spent parsing leaf views and RaBitQ-scoring them into the candidate pool.
    pub leaf_scan_ns: u64,
    /// Nanoseconds spent resolving forwarded rows and deduplicating candidates by `RowId`.
    pub dedup_ns: u64,
    /// Nanoseconds spent in candidate finalization (shortlist selection and exact reranking).
    pub rerank_ns: u64,
    /// Nanoseconds spent resolving `RowId`s to `DocId`s in the profiled collection call.
    pub resolve_ns: u64,
    /// Leaves produced by routing after centroid pruning.
    pub leaves_routed: usize,
    /// Unique leaf ids handed to leaf scoring (accumulates a stale-graph fallback attempt).
    pub leaves_probed: usize,
    /// Candidate count after leaf scanning, before deduplication.
    pub candidates_after_scan: usize,
    /// Candidate count after deduplication by `RowId`.
    pub candidates_after_dedup: usize,
    /// Exact vectors read during reranking (0 when no rerank is configured).
    pub exact_vectors_read: usize,
    /// Number of 1-bit Fastscan survivors entering 2-bit `refine_ex1_candidate`.
    pub ex1_candidates_refined: usize,
    /// Distinct `cf_slabs` 0x02 chunk keys fetched while reranking (8-slot chunk coalescing).
    pub vector_chunks_read: usize,
    /// Whether leaf routing used the centroid graph initially.
    pub used_centroid_graph: bool,
    /// Whether a stale centroid graph fell back to tree routing mid-query.
    pub graph_fell_back: bool,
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
            routing_probe_expand: 2.0,
            nprobe: None,
            centroid_beam_scale: 0.5,
            routing_probe_expand_max_extra: 256,
            auto_nprobe_enabled: false,
            centroid_prune_eps: None,
            adaptive_probing: false,
            adaptive_probing_patience: 8.0,
            use_centroid_graph: false,
            rabitq_scan_threshold: 200_000,
            rabitq_scan_max_selectivity: 0.015,
        }
    }

    /// Auto-scaling probe budget: `nprobe` resolves at query time to
    /// `clamp(ceil(0.5 * sqrt(nlist)), 10, 2048)` and adaptive probing is enabled.
    ///
    /// ```text
    /// let opts = SearchOptions::auto(10).with_rerank(200);
    /// ```
    pub fn auto(k: usize) -> Self {
        let mut opts = Self::new(k, 128);
        opts.auto_nprobe_enabled = true;
        opts.adaptive_probing = true;
        opts
    }

    /// Set the explicit leaf probe budget; see [`SearchOptions::nprobe`].
    pub fn with_nprobe(mut self, nprobe: usize) -> Self {
        self.nprobe = Some(nprobe.max(1));
        self.auto_nprobe_enabled = false;
        self
    }

    /// Set the intermediate-level beam fraction of `nprobe` (clamped to `0.0..=1.0`).
    pub fn with_centroid_beam_scale(mut self, scale: f32) -> Self {
        self.centroid_beam_scale = if scale.is_finite() {
            scale.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self
    }

    /// Set the additive cap on per-level exact centroid re-scoring.
    pub fn with_routing_probe_expand_max_extra(mut self, max_extra: usize) -> Self {
        self.routing_probe_expand_max_extra = max_extra;
        self
    }

    /// Enable SPANN-style centroid distance pruning with relative epsilon `eps`.
    pub fn with_centroid_prune_eps(mut self, eps: f32) -> Self {
        self.centroid_prune_eps = eps.is_finite().then_some(eps.max(0.0));
        self
    }

    /// Enable or disable staged adaptive probing with patience-based early stop.
    pub fn with_adaptive_probing(mut self, enabled: bool) -> Self {
        self.adaptive_probing = enabled;
        self
    }

    /// Set the adaptive-probing patience multiplier (default `8.0`).
    pub fn with_adaptive_probing_patience(mut self, patience: f32) -> Self {
        self.adaptive_probing_patience = if patience.is_finite() && patience > 0.0 {
            patience
        } else {
            8.0
        };
        self
    }

    /// Route leaf selection through the in-memory centroid graph when available.
    pub fn with_centroid_graph(mut self, enabled: bool) -> Self {
        self.use_centroid_graph = enabled;
        self
    }

    /// Resolved leaf probe budget for a collection with `nlist` leaves.
    pub fn resolved_nprobe(&self, nlist: usize) -> usize {
        let raw = match self.nprobe {
            Some(n) => n,
            None if self.auto_nprobe_enabled => auto_nprobe(nlist),
            None => self.beam_width,
        };
        raw.max(1).min(nlist.max(1))
    }

    /// Resolved intermediate-level beam width for `nprobe` probes.
    pub fn resolved_internal_beam(&self, nprobe: usize, avg_internal_fanout: usize) -> usize {
        internal_beam_for(nprobe, self.centroid_beam_scale, avg_internal_fanout)
    }

    /// Per-level exact centroid re-scoring cap for a level keep width of `level_keep`.
    pub fn routing_rerank_cap(&self, level_keep: usize) -> usize {
        routing_rerank_cap_for(
            level_keep,
            self.routing_probe_expand,
            self.routing_probe_expand_max_extra,
        )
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

    /// Set the RaBitQ-to-exact expansion factor for internal-node child routing; see
    /// [`SearchOptions::routing_probe_expand`]. Values below `1.0` are clamped to `1.0`.
    pub fn with_routing_probe_expand(mut self, expand: f32) -> Self {
        self.routing_probe_expand = expand;
        self
    }

    /// Set the maximum materialized row count for brute-force global RaBitQ scanning; see
    /// [`SearchOptions::rabitq_scan_threshold`].
    pub fn with_rabitq_scan_threshold(mut self, threshold: usize) -> Self {
        self.rabitq_scan_threshold = threshold;
        self
    }

    /// Set the maximum filter selectivity for brute-force global RaBitQ scanning; see
    /// [`SearchOptions::rabitq_scan_max_selectivity`].
    pub fn with_rabitq_scan_max_selectivity(mut self, max_selectivity: f64) -> Self {
        self.rabitq_scan_max_selectivity = max_selectivity;
        self
    }
}

/// Auto-scaling leaf probe count: `clamp(ceil(0.5 * sqrt(nlist)), 10, 2048)`.
pub fn auto_nprobe(nlist: usize) -> usize {
    if nlist == 0 {
        return 0;
    }
    let v = (0.5 * (nlist as f64).sqrt()).ceil() as usize;
    v.clamp(10, 2048).min(nlist.max(10))
}

/// Intermediate-level routing beam for `nprobe` leaf probes:
///
/// ```text
/// raw_beam       = max(1, floor(nprobe * centroid_beam_scale))
/// routing_floor  = min(nprobe, 80)
/// coverage_floor = ceil(nprobe / avg_internal_fanout)
/// internal_beam  = min(nprobe, max(raw_beam, routing_floor, coverage_floor))
/// ```
pub fn internal_beam_for(nprobe: usize, centroid_beam_scale: f32, avg_internal_fanout: usize) -> usize {
    if nprobe == 0 {
        return 0;
    }
    let scale = if centroid_beam_scale.is_finite() {
        centroid_beam_scale.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let raw_beam = ((nprobe as f64) * (scale as f64)).floor() as usize;
    let routing_floor = nprobe.min(80);
    let fanout = avg_internal_fanout.max(1);
    let coverage_floor = nprobe.div_ceil(fanout);
    raw_beam
        .max(1)
        .max(routing_floor)
        .max(coverage_floor)
        .min(nprobe)
}

/// Per-level exact centroid re-scoring cap:
/// `min(ceil(level_keep * routing_probe_expand), level_keep + max_extra)`, at least `level_keep`.
pub fn routing_rerank_cap_for(level_keep: usize, routing_probe_expand: f32, max_extra: usize) -> usize {
    if level_keep == 0 {
        return 0;
    }
    let expand = if routing_probe_expand.is_finite() {
        routing_probe_expand.max(1.0)
    } else {
        1.0
    };
    let scaled = ((level_keep as f32) * expand).ceil() as usize;
    scaled.min(level_keep.saturating_add(max_extra)).max(level_keep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_nprobe_formula_and_clamps() {
        assert_eq!(auto_nprobe(1_430_000), 598);
        assert_eq!(auto_nprobe(4), 10);
        assert_eq!(auto_nprobe(0), 0);
        assert_eq!(auto_nprobe(100_000_000), 2048);
    }

    #[test]
    fn internal_beam_floors_and_caps() {
        // raw=1536 dominates at nprobe=3072, scale 0.5.
        assert_eq!(internal_beam_for(3072, 0.5, 160), 1536);
        // routing floor 80 dominates at small nprobe.
        assert_eq!(internal_beam_for(100, 0.5, 160), 80);
        // coverage floor dominates when fanout is tiny.
        assert_eq!(internal_beam_for(100, 0.1, 2), 80);
        assert_eq!(internal_beam_for(10, 0.5, 160), 10);
        assert_eq!(internal_beam_for(0, 0.5, 160), 0);
    }

    #[test]
    fn rerank_cap_additive_cap() {
        assert_eq!(routing_rerank_cap_for(3072, 12.0, 256), 3328);
        assert_eq!(routing_rerank_cap_for(1536, 12.0, 256), 1792);
        assert_eq!(routing_rerank_cap_for(16, 2.0, 256), 32);
        assert_eq!(routing_rerank_cap_for(16, 0.5, 256), 16);
    }

    #[test]
    fn resolved_nprobe_precedence() {
        let legacy = SearchOptions::new(10, 3072);
        assert_eq!(legacy.resolved_nprobe(1_430_000), 3072);
        assert_eq!(legacy.routing_probe_expand, 2.0);
        let auto = SearchOptions::auto(10);
        assert_eq!(auto.resolved_nprobe(1_430_000), 598);
        assert!(auto.adaptive_probing);
        let explicit = SearchOptions::new(10, 16).with_nprobe(42);
        assert_eq!(explicit.resolved_nprobe(1_430_000), 42);
        assert_eq!(explicit.resolved_nprobe(10), 10);
    }
}
