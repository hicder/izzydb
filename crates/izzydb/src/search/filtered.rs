//! Filtered ANN search regimes.

use crate::filter_plan::{
    ColumnFilter, FilterPlanTrace, FilteredSearchRegime, LeafAttrFilter, Resolved, RowOutcome,
    materialize, produce, resolve_adaptive,
};
use crate::planner::{
    AnnShape, CostParams, ExecStats, FilterQuery, PlanContext, PlanNode, ResidualEval,
    ResidualPlan, Selectivity, TraversalMask, VectorPlan, Verifier, plan_vector,
};
use crate::fts_index::FtsIndex;
use crate::simd::LeafCandidate;
use izzydb_core::config::{DistanceMetric, NodeId, RowId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::metric::{
    prepare_vector_cow, search_distance, search_distance_bytes, search_distances_batch,
};
use izzydb_core::rowset::{FastRowSetLookup, RowSet};
use izzydb_core::schema::CollectionSchema;
use izzydb_rabitq::{QueryScratch, RabitqQuantizer, pack_query_bits_into};
use izzydb_storage::codec::{RowView, SegmentState};
use izzydb_storage::node::{AnnMeta, LeafNodeView, PackedInternalNode};
use izzydb_storage::storage::NodeSummaryCache;
use izzydb_storage::{LeafAttrView, SegmentTableSnapshot, Storage};
use rayon::prelude::*;
use std::collections::{BinaryHeap, HashMap};

use super::PostingMembership;
use super::ann::search_at;
use super::score::{RabitqScanQuery, RoutingQuery};
use super::*;

/// Filtered approximate nearest neighbor search. The query planner (`planner`) chooses the regime:
/// - **Exact scan**: materialized sets with `<= exact_scan_threshold` rows
/// - **RaBitQ scan**: bounded, selective materialized sets
/// - **Masked traversal**: sets or leaf-column filters with selectivity `<= 0.5`
/// - **Post-filter**: lazy filters or broad ones
#[allow(clippy::too_many_arguments)]
pub fn search_filtered(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    leaf_parent: &HashMap<NodeId, NodeId>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    schema: &CollectionSchema,
    fts_index: &FtsIndex,
    query: &[f32],
    opts: SearchOptions,
    filter: &Filter,
    config: &TreeConfig,
) -> Result<Vec<(RowId, f32)>> {
    let mut trace = FilterPlanTrace::default();
    search_filtered_with_trace(
        storage,
        internal_cache,
        leaf_parent,
        meta,
        quantizer,
        schema,
        fts_index,
        query,
        opts,
        filter,
        config,
        &mut trace,
    )
}

/// [`search_filtered`] with planner and regime diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn search_filtered_with_trace(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    leaf_parent: &HashMap<NodeId, NodeId>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    schema: &CollectionSchema,
    fts_index: &FtsIndex,
    query: &[f32],
    opts: SearchOptions,
    filter: &Filter,
    config: &TreeConfig,
    trace: &mut FilterPlanTrace,
) -> Result<Vec<(RowId, f32)>> {
    let index = VectorIndex {
        internal_cache,
        leaf_parent,
        meta,
        quantizer,
        config,
        flat_tree: None,
        centroid_graph: None,
    };
    let ctx = index.context(storage, schema, fts_index)?;
    let filter = FilterQuery::new(&ctx, CostParams::for_search(&opts), filter)?;
    let mut stats = ExecStats::default();
    let hits = search_planned(&ctx, &index, query, opts, Some(&filter), &mut stats);
    *trace = stats.filter_trace();
    hits
}

/// The resident ANN index a vector query runs against.
///
/// ```text
/// let index = VectorIndex { internal_cache, leaf_parent, meta, quantizer, config };
/// let ctx = index.context(&storage, &schema, &fts)?;
/// let hits = search_planned(&ctx, &index, &query, opts, Some(&filter), &mut stats)?;
/// ```
pub(crate) struct VectorIndex<'a> {
    /// Internal tree nodes held in memory.
    pub internal_cache: &'a HashMap<NodeId, PackedInternalNode>,
    /// Parent of every leaf; its size is the leaf count.
    pub leaf_parent: &'a HashMap<NodeId, NodeId>,
    /// Tree root and vector counts.
    pub meta: &'a AnnMeta,
    /// Quantizer for leaf and routing codes.
    pub quantizer: &'a RabitqQuantizer,
    /// Tree dimensions and metric.
    pub config: &'a TreeConfig,
    /// Optional contiguous flat centroid arena for unfiltered routing.
    pub flat_tree: Option<&'a izzydb_storage::node::FlatCentroidTree>,
    /// Optional in-memory centroid graph for leaf routing.
    pub centroid_graph: Option<&'a izzydb_storage::node::CentroidGraph>,
}

impl VectorIndex<'_> {
    /// A planning context that includes this index's shape.
    pub(crate) fn context<'c>(
        &self,
        storage: &'c Storage,
        schema: &'c CollectionSchema,
        fts: &'c FtsIndex,
    ) -> Result<PlanContext<'c>> {
        let mut ctx = PlanContext::capture(storage, schema, fts)?;
        ctx.ann = Some(self.shape());
        Ok(ctx)
    }

    /// The statistics the planner needs about this index.
    pub(crate) fn shape(&self) -> AnnShape {
        AnnShape {
            num_vectors: self.meta.num_vectors,
            leaves: self.leaf_parent.len().max(1),
        }
    }
}

/// Plan a vector search and run the plan.
pub(crate) fn search_planned(
    ctx: &PlanContext<'_>,
    index: &VectorIndex<'_>,
    query: &[f32],
    opts: SearchOptions,
    filter: Option<&FilterQuery>,
    stats: &mut ExecStats,
) -> Result<Vec<(RowId, f32)>> {
    let config = index.config;
    if filter.is_some() {
        if opts.beam_width == 0 {
            return Err(TreeError::InvalidConfig("beam_width must be >= 1".into()));
        }
    } else {
        stats.regime = Some(FilteredSearchRegime::Unfiltered);
        return search_at(
            ctx.storage,
            &ctx.snap,
            index.internal_cache,
            index.flat_tree,
            index.centroid_graph,
            index.meta,
            index.shape().leaves,
            index.quantizer,
            query,
            opts,
            config,
            None,
        );
    }
    let q = prepare_vector_cow(query, config.dim, config.metric)?;
    let params = CostParams::for_search(&opts);
    let plan = plan_vector(ctx, &params, &opts, filter)?;
    exec_vector_plan(ctx, index, query, &q, opts, &plan, filter, stats)
}

/// Run a planned vector search.
#[allow(clippy::too_many_arguments)]
fn exec_vector_plan(
    ctx: &PlanContext<'_>,
    index: &VectorIndex<'_>,
    raw_query: &[f32],
    q: &[f32],
    opts: SearchOptions,
    plan: &PlanNode,
    filter: Option<&FilterQuery>,
    stats: &mut ExecStats,
) -> Result<Vec<(RowId, f32)>> {
    let storage = ctx.storage;
    let config = index.config;
    // The only resource the plan cannot check up front: global-mean RaBitQ codes.
    let mut scan_query = None;
    let Resolved { node, mut input } =
        resolve_adaptive(ctx, plan, filter, stats, |arm| {
            if !matches!(arm, PlanNode::Vector(VectorPlan::RabitqScan { .. })) {
                return true;
            }
            scan_query = RabitqScanQuery::prepare(storage, index.quantizer, q, config.metric);
            scan_query.is_some()
        })?;

    // A plan that never produced the filter's rows still reports what it knows about them.
    if input.is_none()
        && let Some(filter) = filter
        && opts.k > 0
        && index.meta.num_vectors > 0
    {
        let leaf_only = matches!(
            node,
            PlanNode::Vector(VectorPlan::MaskedTraversal {
                mask: TraversalMask::Leaf(_),
                ..
            }) | PlanNode::Vector(VectorPlan::PostFilter {
                verifier: Verifier::Leaf(_),
                ..
            })
        );
        if leaf_only {
            filter.record_estimate(ctx, stats)?;
        } else {
            filter.execute(ctx, stats)?;
        }
    }

    let vector = match node {
        PlanNode::Empty => {
            stats.regime = Some(FilteredSearchRegime::Empty);
            return Ok(Vec::new());
        }
        PlanNode::Vector(vector) => vector,
        other => {
            return Err(TreeError::InvariantViolation(format!(
                "vector search cannot run plan {other:?}"
            )));
        }
    };
    let num_vectors = index.meta.num_vectors.max(1) as f64;
    let selectivity_of = |selectivity: &Selectivity, input: Option<&RowOutcome>| match selectivity {
        Selectivity::Fixed(s) => *s,
        Selectivity::Population => {
            let rows = input.and_then(RowOutcome::rows).map_or(0, RowSet::len);
            (rows as f64 / num_vectors).clamp(1e-6, 1.0)
        }
        Selectivity::LazyEstimate => {
            let estimate = match input {
                Some(RowOutcome::Lazy { estimate, .. }) => *estimate,
                _ => 0,
            };
            (estimate.max(1) as f64 / num_vectors).clamp(1e-4, 1.0)
        }
    };

    match vector {
        VectorPlan::Unfiltered => {
            stats.regime = Some(FilteredSearchRegime::Unfiltered);
            search_at(
                storage,
                &ctx.snap,
                index.internal_cache,
                index.flat_tree,
                index.centroid_graph,
                index.meta,
                index.shape().leaves,
                index.quantizer,
                raw_query,
                opts,
                config,
                None,
            )
        }
        VectorPlan::ExactScan { population } => {
            let outcome = produce(ctx, population, input, filter, stats)?;
            let rows = materialize(ctx, &outcome)?;
            if rows.is_empty() {
                stats.regime = Some(FilteredSearchRegime::Empty);
                return Ok(Vec::new());
            }
            stats.regime = Some(FilteredSearchRegime::ExactScan);
            search_exact_rowset(storage, q, &rows, opts.k, config.dim, config.metric)
        }
        VectorPlan::RabitqScan { population, .. } => {
            let outcome = produce(ctx, population, input, filter, stats)?;
            let rows = materialize(ctx, &outcome)?;
            let scan_query = scan_query.ok_or_else(|| {
                TreeError::InvariantViolation("RaBitQ scan planned without scan codes".into())
            })?;
            stats.regime = Some(FilteredSearchRegime::RabitqScan);
            search_rabitq_rowset(
                storage,
                &ctx.snap,
                &scan_query,
                q,
                &rows,
                opts,
                config.dim,
                config.metric,
            )
        }
        VectorPlan::MaskedTraversal {
            mask, selectivity, ..
        } => {
            let s = selectivity_of(selectivity, input.as_deref());
            let produced;
            let (rowset, leaf_filter) = match mask {
                TraversalMask::Leaf(leaf) => (None, Some(&**leaf)),
                TraversalMask::Rows(source) => {
                    produced = produce(ctx, source, input.take(), filter, stats)?;
                    (produced.rows(), None)
                }
            };
            stats.regime = Some(FilteredSearchRegime::MaskedTraversal);
            search_masked_traversal(ctx, index, q, opts, rowset, leaf_filter, s)
        }
        VectorPlan::PostFilter {
            seed,
            verifier,
            selectivity,
        } => {
            let s = selectivity_of(selectivity, input.as_deref());
            let produced = match seed {
                Some(source) => Some(produce(ctx, source, input.take(), filter, stats)?),
                None => None,
            };
            let seed = produced.as_deref().and_then(RowOutcome::rows);
            stats.regime = Some(FilteredSearchRegime::PostFilter);
            search_post_filter(ctx, index, q, opts, verifier, seed, s)
        }
    }
}

pub(super) fn search_exact_rowset(
    storage: &Storage,
    q: &[f32],
    rowset: &RowSet,
    k: usize,
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    let sorted_rows: Vec<RowId> = rowset.iter().collect();
    if sorted_rows.is_empty() {
        return Ok(Vec::new());
    }
    let expected_bytes = dim * 4;
    let mut exact = Vec::with_capacity(sorted_rows.len());
    let mut missing_rows: Vec<RowId> = Vec::new();
    storage.visit_vectors_pinned(&sorted_rows, |idx, opt_slice| {
        let row_id = sorted_rows[idx];
        match opt_slice {
            Some(slice) => {
                if slice.len() != expected_bytes {
                    return Err(TreeError::CorruptedData(format!(
                        "vector {row_id:?} expected {expected_bytes} bytes, got {}",
                        slice.len()
                    )));
                }
                exact.push((row_id, search_distance_bytes(metric, q, slice)));
            }
            None => missing_rows.push(row_id),
        }
        Ok(())
    })?;
    if !missing_rows.is_empty() {
        let row_slices = storage.multi_get_row_bytes_pinned(&missing_rows)?;
        for (&row_id, opt_row) in missing_rows.iter().zip(row_slices.iter()) {
            let slice = opt_row.as_ref().ok_or_else(|| {
                TreeError::InvariantViolation(format!("row {row_id:?} missing in cf_rows"))
            })?;
            let view = RowView::parse(slice)?;
            if view.has_vector() {
                return Err(TreeError::CorruptedData(format!(
                    "missing vector {row_id:?} in vector storage"
                )));
            }
        }
    }
    select_top_k(&mut exact, k, cmp_dist_row);
    Ok(exact)
}

#[derive(Debug, Clone, Copy)]
struct WorstRabitqHit {
    dist: f32,
    row: RowId,
}

impl PartialEq for WorstRabitqHit {
    fn eq(&self, other: &Self) -> bool {
        self.row == other.row && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for WorstRabitqHit {}

impl Ord for WorstRabitqHit {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.row.cmp(&other.row))
    }
}

impl PartialOrd for WorstRabitqHit {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_bounded_rabitq_hit(
    heap: &mut BinaryHeap<WorstRabitqHit>,
    cap: usize,
    dist: f32,
    row: RowId,
) {
    if cap == 0 {
        return;
    }
    if heap.len() < cap {
        heap.push(WorstRabitqHit { dist, row });
    } else if let Some(worst) = heap.peek()
        && dist
            .total_cmp(&worst.dist)
            .then_with(|| row.cmp(&worst.row))
            .is_lt()
    {
        heap.pop();
        heap.push(WorstRabitqHit { dist, row });
    }
}

/// Brute-force score all matching rows in `rowset` using resident per-segment flat 4-bit
/// `cf_rabitq_codes` slabs (with exact `cf_vectors` fallback for open segments), then
/// exact-rerank top candidates.
#[allow(clippy::too_many_arguments)]
fn search_rabitq_rowset(
    storage: &Storage,
    seg_snap: &SegmentTableSnapshot,
    scan_q: &RabitqScanQuery,
    q: &[f32],
    rowset: &RowSet,
    opts: SearchOptions,
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    if opts.k == 0 || rowset.is_empty() {
        return Ok(Vec::new());
    }
    let rerank_cap = opts
        .rerank_candidates
        .map_or(opts.k, |r| r.max(opts.k));

    // Ensure every touched sealed segment has its flat slab cached before scanning.
    let mut missing_segs: Vec<izzydb_core::config::SegmentId> = Vec::new();
    {
        let cache = storage.rabitq_code_cache();
        for (seg, _) in rowset.segments() {
            let is_chunked = seg_snap.get(*seg).is_some_and(|e| {
                matches!(
                    e.meta.state,
                    SegmentState::Sealed | SegmentState::Building | SegmentState::Forwarding
                )
            });
            if is_chunked && cache.segment_slab(*seg).is_none() {
                missing_segs.push(*seg);
            }
        }
    }
    let overflow = if missing_segs.is_empty() {
        HashMap::new()
    } else {
        storage.ensure_rabitq_segments_cached(&missing_segs, seg_snap)?
    };

    let mut heap: BinaryHeap<WorstRabitqHit> = BinaryHeap::with_capacity(rerank_cap);
    let mut open_rows: Vec<RowId> = Vec::new();
    let mut evicted_rows: Vec<RowId> = Vec::new();

    {
        let cache = storage.rabitq_code_cache();
        let scan_slice = |seg_items: &[(izzydb_core::config::SegmentId, roaring::RoaringBitmap)]| {
            const BATCH: usize = 256;
            let mut locals_buf = [0u32; BATCH];
            let mut dists_buf = [0.0f32; BATCH];
            let mut local_heap: BinaryHeap<WorstRabitqHit> = BinaryHeap::with_capacity(rerank_cap);
            let mut local_open: Vec<RowId> = Vec::new();
            let mut local_evicted: Vec<RowId> = Vec::new();
            for (seg, bm) in seg_items {
                let Some(entry) = seg_snap.get(*seg) else {
                    continue;
                };
                let is_chunked = matches!(
                    entry.meta.state,
                    SegmentState::Sealed | SegmentState::Building | SegmentState::Forwarding
                );
                if !is_chunked {
                    for local in bm {
                        local_open.push(RowId::new(*seg, local));
                    }
                    continue;
                }
                let Some(slab) = cache
                    .segment_slab(*seg)
                    .map(|arc| &**arc)
                    .or_else(|| overflow.get(seg).map(|arc| &**arc))
                else {
                    for local in bm {
                        local_evicted.push(RowId::new(*seg, local));
                    }
                    continue;
                };

                let mut n = 0usize;
                for local in bm {
                    locals_buf[n] = local;
                    n += 1;
                    if n == BATCH {
                        scan_q.score_batch(slab, &locals_buf, &mut dists_buf);
                        for i in 0..BATCH {
                            let d = dists_buf[i];
                            if !d.is_nan() {
                                push_bounded_rabitq_hit(
                                    &mut local_heap,
                                    rerank_cap,
                                    d,
                                    RowId::new(*seg, locals_buf[i]),
                                );
                            }
                        }
                        n = 0;
                    }
                }
                if n > 0 {
                    scan_q.score_batch(slab, &locals_buf[..n], &mut dists_buf[..n]);
                    for i in 0..n {
                        let d = dists_buf[i];
                        if !d.is_nan() {
                            push_bounded_rabitq_hit(
                                &mut local_heap,
                                rerank_cap,
                                d,
                                RowId::new(*seg, locals_buf[i]),
                            );
                        }
                    }
                }
            }
            (local_heap, local_open, local_evicted)
        };

        let segs = rowset.segments();
        if rowset.len() >= 16_384 && segs.len() >= 4 {
            let workers = rayon::current_num_threads().min(segs.len()).max(1);
            let per_worker = segs.len().div_ceil(workers);
            let partials: Vec<_> = segs
                .par_chunks(per_worker)
                .map(scan_slice)
                .collect();
            for (lh, lo, le) in partials {
                for hit in lh {
                    push_bounded_rabitq_hit(&mut heap, rerank_cap, hit.dist, hit.row);
                }
                open_rows.extend(lo);
                evicted_rows.extend(le);
            }
            if !open_rows.is_empty() {
                open_rows.sort_unstable();
            }
            if !evicted_rows.is_empty() {
                evicted_rows.sort_unstable();
            }
        } else {
            let (lh, lo, le) = scan_slice(segs);
            heap = lh;
            open_rows = lo;
            evicted_rows = le;
        }
    }

    if !evicted_rows.is_empty() {
        let mut chunk_keys: Vec<(izzydb_core::config::SegmentId, u32)> = Vec::new();
        for &row in &evicted_rows {
            let key = (row.seg(), row.rabitq_chunk_idx());
            if chunk_keys.last().copied() != Some(key) {
                chunk_keys.push(key);
            }
        }
        let fetched = storage.multi_get_rabitq_chunks_pinned(&chunk_keys, true)?;
        let mut key_idx = 0usize;
        for &row in &evicted_rows {
            let key = (row.seg(), row.rabitq_chunk_idx());
            while chunk_keys[key_idx] != key {
                key_idx += 1;
            }
            if let Some(slice) = fetched[key_idx].as_deref() {
                let view = izzydb_storage::RabitqChunkView::parse(slice, scan_q.rabitq_words())?;
                if let Some(slot_bytes) = view.slot_bytes(row.rabitq_chunk_slot()) {
                    let dist = scan_q.score_slot_bytes(slot_bytes);
                    if !dist.is_nan() {
                        push_bounded_rabitq_hit(&mut heap, rerank_cap, dist, row);
                    }
                }
            }
        }
    }

    let mut exact_open: Vec<(RowId, f32)> = Vec::new();
    if !open_rows.is_empty() {
        let expected_bytes = dim * 4;
        storage.visit_vectors_pinned(&open_rows, |idx, opt_slice| {
            if let Some(slice) = opt_slice {
                if slice.len() != expected_bytes {
                    return Err(TreeError::CorruptedData(format!(
                        "vector {:?} expected {expected_bytes} bytes, got {}",
                        open_rows[idx],
                        slice.len()
                    )));
                }
                exact_open.push((open_rows[idx], search_distance_bytes(metric, q, slice)));
            }
            Ok(())
        })?;
        select_top_k(&mut exact_open, opts.k, cmp_dist_row);
    }

    if opts.rerank_candidates.is_none() {
        let mut out: Vec<(RowId, f32)> = heap
            .into_iter()
            .map(|h| (h.row, h.dist))
            .chain(exact_open)
            .collect();
        select_top_k(&mut out, opts.k, cmp_dist_row);
        return Ok(out);
    }

    let mut shortlist_rows: Vec<RowId> = heap.into_iter().map(|h| h.row).collect();
    shortlist_rows.sort_unstable();
    let mut results = if shortlist_rows.is_empty() {
        Vec::new()
    } else {
        score_exact_vectors_scattered(storage, q, &shortlist_rows, opts.k, dim, metric)?
    };
    if !exact_open.is_empty() {
        results.extend(exact_open);
        select_top_k(&mut results, opts.k, cmp_dist_row);
    }
    Ok(results)
}

pub(super) fn search_masked_traversal(
    ctx: &PlanContext<'_>,
    index: &VectorIndex<'_>,
    q: &[f32],
    opts: SearchOptions,
    rowset: Option<&RowSet>,
    leaf_filter: Option<&LeafAttrFilter>,
    selectivity: f64,
) -> Result<Vec<(RowId, f32)>> {
    let VectorIndex {
        internal_cache,
        meta,
        quantizer,
        config,
        ..
    } = *index;
    let storage = ctx.storage;
    let seg_snap = &*ctx.snap;
    let total_leaves = index.shape().leaves;
    let dim = config.dim;
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let inv_sqrt_padded_dim = quantizer.inv_sqrt_padded_dim();

    let mut scratch = QueryScratch::new(padded_dim, rabitq_words);
    quantizer.rotate_into(q, &mut scratch.rot_q);
    let dot_q_meta = if config.metric == DistanceMetric::DotProduct {
        Some(pack_query_bits_into(&scratch.rot_q, &mut scratch.planes))
    } else {
        None
    };
    let mut score_ctx = LeafScoreContext {
        q,
        scratch: &mut scratch,
        dot_q_meta,
        inv_sqrt_padded_dim,
        padded_dim,
        rabitq_words,
        metric: config.metric,
        prune_threshold: None,
    };

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let default_max = ((opts.beam_width as f64 / selectivity * 1.5).ceil() as usize)
        .clamp(opts.beam_width, total_leaves.max(opts.beam_width));
    let max_expanded = opts
        .max_expanded_leaves
        .unwrap_or(default_max)
        .max(opts.beam_width);

    let dropped = storage.dropped_segments_snapshot();
    let need_liveness_resolve =
        !seg_snap.has_deletes_or_forwarding.is_empty() || !dropped.is_empty();
    let row_lookup = rowset.map(FastRowSetLookup::new);
    let pruner = leaf_filter.filter(|f| opts.summary_pruning && f.can_prune_summaries());
    let summary_guard = storage.node_summaries_guard();

    let mut probed_leaves = 0usize;
    let mut batch_target = opts.beam_width;
    let mut candidates: Vec<LeafCandidate> = Vec::with_capacity(target.max(opts.beam_width * 16));
    let mut batch_leaves: Vec<NodeId> = Vec::new();
    let mut mask_buf: Vec<u64> = Vec::new();
    let mut any_forwarded = false;
    let routing_query =
        RoutingQuery::prepare(storage, quantizer, q, config.metric, meta.root_level);
    let mut traversal = StagedTraversal::new(
        meta.root_id,
        meta.root_level,
        opts.beam_width,
        max_expanded,
        opts.descent_gap_scale,
        opts.routing_probe_expand,
        opts.routing_probe_expand_max_extra,
        routing_query.as_ref(),
    );
    traversal.seed_leaves(
        &summary_guard,
        internal_cache,
        q,
        dim,
        config.metric,
        pruner,
    )?;

    while probed_leaves < max_expanded && !traversal.is_exhausted() {
        let remaining = max_expanded - probed_leaves;
        let take_limit = batch_target.min(remaining);
        batch_leaves.clear();
        traversal.take_leaves(
            take_limit,
            remaining,
            &mut batch_leaves,
            &summary_guard,
            internal_cache,
            q,
            dim,
            config.metric,
            pruner,
        )?;
        if batch_leaves.is_empty() {
            break;
        }
        probed_leaves += batch_leaves.len();
        batch_leaves.sort_unstable();
        batch_leaves.dedup();

        let leaf_slices = storage.multi_get_leaf_nodes_pinned(&batch_leaves)?;
        for (leaf_id, opt_slice) in batch_leaves.iter().copied().zip(leaf_slices.iter()) {
            let slice = opt_slice.as_ref().ok_or_else(|| {
                TreeError::CorruptedData(format!("missing leaf blob for leaf {leaf_id}"))
            })?;
            let view = LeafNodeView::parse(slice, dim, padded_dim, rabitq_words)?;
            if view.live_count == 0 {
                continue;
            }
            let (any_live, leaf_forwarded) = build_effective_mask_with_rowset(
                &view,
                seg_snap,
                &dropped,
                need_liveness_resolve,
                row_lookup.as_ref(),
                &mut mask_buf,
            );
            if !any_live {
                continue;
            }
            if let Some(filter) = leaf_filter {
                let attr_view = if view.attr_bytes.is_empty() {
                    LeafAttrView::empty(view.slot_cap)
                } else {
                    LeafAttrView::parse(view.attr_bytes)?
                };
                if !filter.and_mask(&attr_view, &mut mask_buf) {
                    continue;
                }
            }
            any_forwarded |= leaf_forwarded;
            score_leaf_view(&view, Some(&mask_buf), &mut score_ctx, &mut candidates);
        }
        // Replicated/forwarded RowIds across leaves must not count twice toward `target`.
        dedup_candidates(&mut candidates);

        if (candidates.len() >= target && probed_leaves >= opts.beam_width)
            || traversal.is_exhausted()
            || probed_leaves >= max_expanded
        {
            break;
        }
        batch_target = batch_target.saturating_mul(2);
    }

    if any_forwarded {
        resolve_and_dedup_forwarded(seg_snap, &dropped, &mut candidates);
    }
    finalize_candidates(
        storage,
        q,
        candidates,
        opts.k,
        opts.rerank_candidates,
        dim,
        config.metric,
    )
}

pub(super) fn search_post_filter(
    ctx: &PlanContext<'_>,
    index: &VectorIndex<'_>,
    q: &[f32],
    opts: SearchOptions,
    verifier: &Verifier,
    seed: Option<&RowSet>,
    selectivity: f64,
) -> Result<Vec<(RowId, f32)>> {
    let VectorIndex {
        internal_cache,
        meta,
        quantizer,
        config,
        ..
    } = *index;
    let storage = ctx.storage;
    let seg_snap = &*ctx.snap;
    let total_leaves = index.shape().leaves;
    let (leaf_filter, residual) = match verifier {
        Verifier::SeedOnly => (None, None),
        Verifier::Leaf(leaf) => (Some(&**leaf), None),
        Verifier::Residual(residual) => (None, Some(&**residual)),
    };
    let by_postings = |r: &&ResidualPlan| r.eval.contains(&ResidualEval::PostingMembership);
    let mut posting_membership = match residual.filter(by_postings) {
        Some(residual) => PostingMembership::for_filter(ctx.schema, &residual.filter)?,
        None => None,
    };
    let dim = config.dim;
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let inv_sqrt_padded_dim = quantizer.inv_sqrt_padded_dim();

    let mut scratch = QueryScratch::new(padded_dim, rabitq_words);
    quantizer.rotate_into(q, &mut scratch.rot_q);
    let dot_q_meta = if config.metric == DistanceMetric::DotProduct {
        Some(pack_query_bits_into(&scratch.rot_q, &mut scratch.planes))
    } else {
        None
    };
    let mut score_ctx = LeafScoreContext {
        q,
        scratch: &mut scratch,
        dot_q_meta,
        inv_sqrt_padded_dim,
        padded_dim,
        rabitq_words,
        metric: config.metric,
        prune_threshold: None,
    };

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let default_max = ((opts.beam_width as f64 / selectivity * 1.5).ceil() as usize)
        .clamp(opts.beam_width, total_leaves.max(opts.beam_width));
    let max_expanded = opts
        .max_expanded_leaves
        .unwrap_or(default_max)
        .max(opts.beam_width);

    let dropped = storage.dropped_segments_snapshot();
    let need_liveness = !seg_snap.has_deletes_or_forwarding.is_empty() || !dropped.is_empty();
    let seed_lookup = seed.map(FastRowSetLookup::new);
    let pruner = leaf_filter.filter(|f| opts.summary_pruning && f.can_prune_summaries());
    let summary_guard = storage.node_summaries_guard();

    let mut probed_leaves = 0usize;
    let mut batch_target = opts.beam_width;
    let mut verified: Vec<LeafCandidate> = Vec::with_capacity(target.max(opts.beam_width * 16));
    let mut seen_rows: std::collections::HashSet<RowId> = std::collections::HashSet::new();
    let mut batch_leaves: Vec<NodeId> = Vec::new();
    let mut batch_cands: Vec<LeafCandidate> = Vec::new();
    let mut mask_buf: Vec<u64> = Vec::new();
    let column_filter = residual
        .filter(|r| r.eval.contains(&ResidualEval::ColumnBlocks))
        .and_then(|r| ColumnFilter::new(ctx.schema, &r.filter));
    let routing_query =
        RoutingQuery::prepare(storage, quantizer, q, config.metric, meta.root_level);
    let mut traversal = StagedTraversal::new(
        meta.root_id,
        meta.root_level,
        opts.beam_width,
        max_expanded,
        opts.descent_gap_scale,
        opts.routing_probe_expand,
        opts.routing_probe_expand_max_extra,
        routing_query.as_ref(),
    );
    traversal.seed_leaves(
        &summary_guard,
        internal_cache,
        q,
        dim,
        config.metric,
        pruner,
    )?;

    while probed_leaves < max_expanded && !traversal.is_exhausted() {
        let remaining = max_expanded - probed_leaves;
        let take_limit = batch_target.min(remaining);
        batch_leaves.clear();
        traversal.take_leaves(
            take_limit,
            remaining,
            &mut batch_leaves,
            &summary_guard,
            internal_cache,
            q,
            dim,
            config.metric,
            pruner,
        )?;
        if batch_leaves.is_empty() {
            break;
        }
        probed_leaves += batch_leaves.len();
        batch_leaves.sort_unstable();
        batch_leaves.dedup();

        batch_cands.clear();
        let leaf_slices = storage.multi_get_leaf_nodes_pinned(&batch_leaves)?;
        let mut batch_forwarded = false;

        for (leaf_id, opt_slice) in batch_leaves.iter().copied().zip(leaf_slices.iter()) {
            let slice = opt_slice.as_ref().ok_or_else(|| {
                TreeError::CorruptedData(format!("missing leaf blob for leaf {leaf_id}"))
            })?;
            let view = LeafNodeView::parse(slice, dim, padded_dim, rabitq_words)?;
            if view.live_count == 0 {
                continue;
            }
            if leaf_filter.is_none() && !need_liveness && seed.is_none() {
                let allowed_slots = if view.has_tombstones() {
                    view.copy_live_mask_into(&mut mask_buf);
                    Some(mask_buf.as_slice())
                } else {
                    None
                };
                score_leaf_view(&view, allowed_slots, &mut score_ctx, &mut batch_cands);
            } else {
                let (any_live, leaf_forwarded) = build_effective_mask_with_rowset(
                    &view,
                    seg_snap,
                    &dropped,
                    need_liveness,
                    seed_lookup.as_ref(),
                    &mut mask_buf,
                );
                if !any_live {
                    continue;
                }
                if let Some(filter) = leaf_filter {
                    let attr_view = if view.attr_bytes.is_empty() {
                        LeafAttrView::empty(view.slot_cap)
                    } else {
                        LeafAttrView::parse(view.attr_bytes)?
                    };
                    if !filter.and_mask(&attr_view, &mut mask_buf) {
                        continue;
                    }
                }
                batch_forwarded |= leaf_forwarded;
                score_leaf_view(&view, Some(&mask_buf), &mut score_ctx, &mut batch_cands);
            }
        }

        if batch_forwarded {
            resolve_and_dedup_forwarded(seg_snap, &dropped, &mut batch_cands);
        }
        // Skip RowIds already verified from an earlier leaf (replica copies), keeping the
        // minimum-distance copy of each new row.
        dedup_candidates(&mut batch_cands);
        batch_cands.retain(|c| seen_rows.insert(RowId(c.doc_id)));

        if let Some(postings) = &mut posting_membership {
            postings.retain_matches(storage, seg_snap, &mut batch_cands)?;
            verified.extend_from_slice(&batch_cands);
        } else if let Some(residual) = residual {
            batch_cands.sort_unstable_by(cmp_cand_dist_id);
            let mut chunk_buf: Vec<(RowId, LeafCandidate)> = Vec::new();
            let mut rows_buf: Vec<RowId> = Vec::new();
            let mut i = 0usize;
            while i < batch_cands.len() {
                let remaining_end = if verified.len() >= target {
                    select_top_k(&mut verified, target, cmp_cand_dist_id);
                    let cut = verified[target - 1];
                    if cmp_cand_dist_id(&batch_cands[i], &cut).is_gt() {
                        break;
                    }
                    i + batch_cands[i..].partition_point(|c| cmp_cand_dist_id(c, &cut).is_le())
                } else {
                    batch_cands.len()
                };

                let need = target.saturating_sub(verified.len()).max(1);
                let chunk_len = ((need as f64 / selectivity) * 1.2).ceil() as usize;
                let chunk_len = chunk_len.clamp(32, 512).min(remaining_end - i);

                chunk_buf.clear();
                chunk_buf.extend(
                    batch_cands[i..i + chunk_len]
                        .iter()
                        .map(|&c| (RowId(c.doc_id), c)),
                );
                chunk_buf.sort_unstable_by_key(|&(r, _)| r);
                chunk_buf.dedup_by_key(|(r, _)| *r);
                rows_buf.clear();
                rows_buf.extend(chunk_buf.iter().map(|&(r, _)| r));

                if let Some(filter) = &column_filter
                    && let Some(matches) = filter.match_candidates(
                        storage,
                        |seg| residual.uses_columns(ctx.seg_classes().class_of(seg)),
                        &rows_buf,
                    )?
                {
                    let mut matches = matches.into_iter();
                    chunk_buf.retain(|&(_, candidate)| match matches.next().unwrap() {
                        Some(true) => {
                            verified.push(candidate);
                            false
                        }
                        Some(false) => false,
                        None => true,
                    });
                    rows_buf.clear();
                    rows_buf.extend(chunk_buf.iter().map(|&(r, _)| r));
                }
                if !chunk_buf.is_empty() {
                    verify_chunk(
                        ctx,
                        residual,
                        &chunk_buf,
                        &rows_buf,
                        &mut verified,
                    )?;
                }
                i += chunk_len;
            }
        } else {
            verified.extend_from_slice(&batch_cands);
        }

        if (verified.len() >= target && probed_leaves >= opts.beam_width)
            || traversal.is_exhausted()
            || probed_leaves >= max_expanded
        {
            break;
        }
        batch_target = batch_target.saturating_mul(2);
    }

    verified.sort_unstable_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.dist.total_cmp(&b.dist))
    });
    verified.dedup_by_key(|c| c.doc_id);
    finalize_candidates(
        storage,
        q,
        verified,
        opts.k,
        opts.rerank_candidates,
        dim,
        config.metric,
    )
}

fn verify_chunk(
    ctx: &PlanContext<'_>,
    residual: &ResidualPlan,
    chunk: &[(RowId, LeafCandidate)],
    rows: &[RowId],
    verified: &mut Vec<LeafCandidate>,
) -> Result<()> {
    let (storage, schema, fts_index) = (ctx.storage, ctx.schema, ctx.fts);
    let res_filter = &residual.filter;
    let slices = storage.multi_get_row_bytes_pinned(rows)?;
    for (&(row, cand), opt_slice) in chunk.iter().zip(slices.iter()) {
        let slice = opt_slice.as_ref().ok_or_else(|| {
            TreeError::InvariantViolation(format!("row {row:?} missing in cf_rows"))
        })?;
        let view = RowView::parse(slice)?;
        if view.matches_filter(
            schema,
            res_filter,
            &mut |kind, attr, query, last_as_prefix, val| {
                fts_index.matches_fts_attr(schema, kind, attr, query, last_as_prefix, val)
            },
        )? {
            verified.push(cand);
        }
    }
    Ok(())
}

/// Staged best-first tree traversal that keeps internal-node expansion separate from the
/// bounded leaf frontier.
///
/// The initial pass performs level-by-level beam descent while retaining unexpanded sibling
/// internal nodes. Fallback expansion then pops the best remaining internal node only when the
/// leaf frontier lacks candidates or the internal node's *predicted leaf distance* beats the
/// best queued leaf.
///
/// The prediction adds [`DescentGaps`] to the raw centroid distance. A parent centroid is an
/// average of its children, so it usually sits closer to the query than any of them; comparing
/// raw distances would expand nearly every reachable internal node before popping a leaf.
///
/// ```text
/// let mut traversal = StagedTraversal::new(meta.root_id, meta.root_level, 8, 128, 0.5, 2.0, 256, None);
/// traversal.seed_leaves(&summaries, &internal_cache, q, dim, metric, pruner)?;
/// traversal.take_leaves(8, 128, &mut out, &summaries, &internal_cache, q, dim, metric, pruner)?;
/// ```
pub(super) struct StagedTraversal<'q> {
    /// Unexpanded internal nodes, bucketed by tree level (`0` is unused).
    internal_by_level: Vec<BinaryHeap<HeapEntry>>,
    /// Bounded frontier of leaf centroids.
    leaf_queue: BoundedLeafQueue,
    /// Number of internal nodes expanded per level during the initial beam descent.
    beam_width: usize,
    /// Root node id.
    root_id: NodeId,
    /// Root level (`0` when the root is a leaf).
    root_level: u8,
    /// Scratch distance buffer reused across internal-node expansions.
    dists: Vec<f32>,
    /// Per-query parent-to-child distance gaps used to rank internal nodes against leaves.
    gaps: DescentGaps,
    /// Multiplier for exact centroid re-scoring after RaBitQ child filtering.
    probe_expand: f32,
    /// Additive cap on exact centroid re-scoring per expansion.
    probe_expand_max_extra: usize,
    /// Optional RaBitQ routing state used to pre-filter internal-node child centroids.
    routing_query: Option<&'q RoutingQuery>,
    /// Scratch RaBitQ candidate buffer reused across `score_node` calls.
    approx: Vec<LeafCandidate>,
    /// Scratch `(parent_idx, child_idx, dist)` buffer for batched frontier reranking.
    rabitq_candidates: Vec<(usize, usize, f32)>,
}

impl<'q> StagedTraversal<'q> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        root_id: NodeId,
        root_level: u8,
        beam_width: usize,
        max_expanded: usize,
        gap_scale: f32,
        probe_expand: f32,
        probe_expand_max_extra: usize,
        routing_query: Option<&'q RoutingQuery>,
    ) -> Self {
        Self {
            internal_by_level: (0..=root_level as usize)
                .map(|_| BinaryHeap::new())
                .collect(),
            leaf_queue: BoundedLeafQueue::new(max_expanded),
            beam_width,
            root_id,
            root_level,
            dists: Vec::new(),
            gaps: DescentGaps::new(root_level, gap_scale),
            probe_expand,
            probe_expand_max_extra,
            routing_query,
            approx: Vec::new(),
            rabitq_candidates: Vec::new(),
        }
    }

    /// Run the initial level-by-level beam descent, populating the leaf frontier.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn seed_leaves(
        &mut self,
        summaries: &NodeSummaryCache,
        internal_cache: &HashMap<NodeId, PackedInternalNode>,
        q: &[f32],
        dim: usize,
        metric: DistanceMetric,
        pruner: Option<&LeafAttrFilter>,
    ) -> Result<()> {
        if self.root_level == 0 {
            self.leaf_queue.push(HeapEntry {
                dist: 0.0,
                node_id: self.root_id,
                level: 0,
            });
            return Ok(());
        }

        let mut frontier: Vec<(NodeId, f32)> = vec![(self.root_id, 0.0)];
        for child_level in (0..self.root_level).rev() {
            self.expand_parents(
                &frontier,
                child_level,
                summaries,
                internal_cache,
                q,
                dim,
                metric,
                pruner,
            )?;
            frontier.clear();
            let level_heap = &mut self.internal_by_level[child_level as usize];
            for _ in 0..self.beam_width {
                match level_heap.pop() {
                    Some(entry) => frontier.push((entry.node_id, entry.dist)),
                    None => break,
                }
            }
            if frontier.is_empty() {
                break;
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn is_exhausted(&self) -> bool {
        self.leaf_queue.is_empty() && self.best_internal_dist().is_none()
    }

    /// Best (smallest) predicted leaf distance among all retained internal nodes.
    ///
    /// Each level's heap top is shifted by that level's [`DescentGaps::offset`], so internal
    /// nodes at different levels and queued leaves are compared on the same scale.
    fn best_internal_dist(&self) -> Option<f32> {
        self.best_internal().map(|(_, dist)| dist)
    }

    /// Level index and predicted leaf distance of the best retained internal node.
    fn best_internal(&self) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, heap) in self.internal_by_level.iter().enumerate().skip(1) {
            if let Some(entry) = heap.peek() {
                let predicted = entry.dist + self.gaps.offset(idx);
                if best.is_none_or(|(_, d)| predicted.total_cmp(&d).is_lt()) {
                    best = Some((idx, predicted));
                }
            }
        }
        best
    }

    fn pop_best_internal(&mut self) -> Option<HeapEntry> {
        let (idx, _) = self.best_internal()?;
        self.internal_by_level[idx].pop()
    }

    /// Push one child entry into `leaf_queue` or `internal_by_level[child_level]`.
    #[inline]
    fn push_child(&mut self, dist: f32, child_id: NodeId, child_level: u8) {
        let entry = HeapEntry {
            dist,
            node_id: child_id,
            level: child_level,
        };
        if child_level == 0 {
            self.leaf_queue.push(entry);
        } else {
            self.internal_by_level[child_level as usize].push(entry);
        }
    }

    /// Score all children of `parents` at `child_level + 1` (via RaBitQ routing codes + exact
    /// centroid re-scoring for top candidates when available) and enqueue non-pruned children.
    #[allow(clippy::too_many_arguments)]
    fn expand_parents(
        &mut self,
        parents: &[(NodeId, f32)],
        child_level: u8,
        summaries: &NodeSummaryCache,
        internal_cache: &HashMap<NodeId, PackedInternalNode>,
        q: &[f32],
        dim: usize,
        metric: DistanceMetric,
        pruner: Option<&LeafAttrFilter>,
    ) -> Result<()> {
        if self.routing_query.is_none() {
            for &(node_id, parent_dist) in parents {
                let node = internal_node(internal_cache, node_id)?;
                search_distances_batch(metric, q, &node.child_centroids, dim, &mut self.dists);
                if node_id != self.root_id {
                    self.gaps.record(child_level, parent_dist, &self.dists);
                }
                for i in 0..node.child_ids.len() {
                    let child_id = node.child_ids[i];
                    if !pruned_child(summaries, pruner, child_id) {
                        self.push_child(self.dists[i], child_id, child_level);
                    }
                }
            }
            return Ok(());
        }

        let rq = self.routing_query.expect("checked Some above");
        self.rabitq_candidates.clear();
        // Per RaBitQ-scored parent: `(node, node_id, parent_dist, min_child_idx, min_exact_seen)`
        let mut scored_parents: Vec<(&PackedInternalNode, NodeId, f32, usize, f32)> =
            Vec::with_capacity(parents.len());

        for &(node_id, parent_dist) in parents {
            let node = internal_node(internal_cache, node_id)?;
            if rq.score_node(node, &mut self.approx) {
                let parent_idx = scored_parents.len();
                let mut best_idx = 0usize;
                let mut best_approx = f32::INFINITY;
                for c in &self.approx {
                    let child_idx = c.doc_id as usize;
                    if c.dist.total_cmp(&best_approx).is_lt() {
                        best_approx = c.dist;
                        best_idx = child_idx;
                    }
                    let child_id = node.child_ids[child_idx];
                    if !pruned_child(summaries, pruner, child_id) {
                        self.rabitq_candidates.push((parent_idx, child_idx, c.dist));
                    }
                }
                scored_parents.push((node, node_id, parent_dist, best_idx, f32::INFINITY));
            } else {
                search_distances_batch(metric, q, &node.child_centroids, dim, &mut self.dists);
                if node_id != self.root_id {
                    self.gaps.record(child_level, parent_dist, &self.dists);
                }
                for i in 0..node.child_ids.len() {
                    let child_id = node.child_ids[i];
                    if !pruned_child(summaries, pruner, child_id) {
                        self.push_child(self.dists[i], child_id, child_level);
                    }
                }
            }
        }

        let frontier_rerank = routing_rerank_cap_for(
            self.beam_width,
            self.probe_expand,
            self.probe_expand_max_extra,
        );
        // `seed_leaves` selects up to `beam_width` winners across the root/frontier, whereas
        // `expand_one` expands a single non-root node (~100 children) into the priority queues.
        let rerank_n = if parents.len() == 1 && parents[0].0 != self.root_id {
            ((2.0 * self.probe_expand.max(1.0)).ceil() as usize)
                .clamp((self.beam_width / 2).max(1), frontier_rerank)
        } else {
            frontier_rerank
        };
        let rerank_len = rerank_n.min(self.rabitq_candidates.len());
        if self.rabitq_candidates.len() > rerank_len && rerank_len > 0 {
            self.rabitq_candidates
                .select_nth_unstable_by(rerank_len - 1, |a, b| {
                    a.2.total_cmp(&b.2)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });
        }
        for i in 0..rerank_len {
            let (parent_idx, child_idx, _) = self.rabitq_candidates[i];
            let node = scored_parents[parent_idx].0;
            let exact = search_distance(metric, q, node.child_centroid(child_idx, dim));
            self.rabitq_candidates[i].2 = exact;
            if exact.total_cmp(&scored_parents[parent_idx].4).is_lt() {
                scored_parents[parent_idx].4 = exact;
            }
        }
        for &(node, node_id, parent_dist, best_idx, mut min_exact) in &scored_parents {
            if node_id == self.root_id || node.child_ids.is_empty() {
                continue;
            }
            if !min_exact.is_finite() {
                min_exact = search_distance(metric, q, node.child_centroid(best_idx, dim));
            }
            self.gaps
                .record(child_level, parent_dist, std::slice::from_ref(&min_exact));
        }
        for i in 0..self.rabitq_candidates.len() {
            let (parent_idx, child_idx, dist) = self.rabitq_candidates[i];
            let child_id = scored_parents[parent_idx].0.child_ids[child_idx];
            self.push_child(dist, child_id, child_level);
        }
        Ok(())
    }

    /// Expand one retained internal node, pushing children into the leaf frontier or their
    /// respective internal level.
    #[allow(clippy::too_many_arguments)]
    fn expand_one(
        &mut self,
        summaries: &NodeSummaryCache,
        internal_cache: &HashMap<NodeId, PackedInternalNode>,
        q: &[f32],
        dim: usize,
        metric: DistanceMetric,
        pruner: Option<&LeafAttrFilter>,
    ) -> Result<bool> {
        let Some(item) = self.pop_best_internal() else {
            return Ok(false);
        };
        debug_assert!(item.level > 0);
        let child_level = item.level - 1;
        let parents = [(item.node_id, item.dist)];
        self.expand_parents(
            &parents,
            child_level,
            summaries,
            internal_cache,
            q,
            dim,
            metric,
            pruner,
        )?;
        Ok(true)
    }

    /// Pull up to `limit` nearest leaves into `out`, expanding promising internal nodes when
    /// the frontier cannot fill the batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_leaves(
        &mut self,
        limit: usize,
        remaining_budget: usize,
        out: &mut Vec<NodeId>,
        summaries: &NodeSummaryCache,
        internal_cache: &HashMap<NodeId, PackedInternalNode>,
        q: &[f32],
        dim: usize,
        metric: DistanceMetric,
        pruner: Option<&LeafAttrFilter>,
    ) -> Result<()> {
        self.leaf_queue.set_cap(remaining_budget);
        while out.len() < limit {
            match (self.leaf_queue.best_dist(), self.best_internal_dist()) {
                (Some(leaf), Some(internal)) if internal < leaf => {
                    if !self.expand_one(summaries, internal_cache, q, dim, metric, pruner)? {
                        break;
                    }
                }
                (Some(_), _) => match self.leaf_queue.pop_best() {
                    Some(node_id) => out.push(node_id),
                    None => break,
                },
                (None, Some(_)) => {
                    if !self.expand_one(summaries, internal_cache, q, dim, metric, pruner)? {
                        break;
                    }
                }
                (None, None) => break,
            }
        }
        Ok(())
    }
}

/// Per-query running estimate of how much farther the closest child centroid is than its
/// parent centroid, tracked separately for each child level and scaled by
/// `SearchOptions::descent_gap_scale`.
///
/// It is used by [`StagedTraversal`] to turn an internal node's raw centroid distance into a
/// predicted distance of its best descendant leaf, so the fallback loop does not expand an
/// internal node just because averaged centroids look close. Gaps start at `0.0`, which keeps
/// the old raw-distance behavior until the first expansion at that level is observed, and
/// negative averages are clamped to `0.0` so the estimate never makes a node look closer.
///
/// ```text
/// expand node at level 1 (dist 43.0), children at level 0: min child dist 85.0
///   -> gap[0] = 42.0
/// level-1 node with dist 44.0 now predicts 44.0 + scale × gap[0]   (scale 1.0 -> 86.0)
/// level-2 node with dist 40.0 predicts 40.0 + scale × (gap[1] + gap[0])
/// ```
#[derive(Debug, Clone)]
struct DescentGaps {
    /// Sum of `min(child dists) - parent dist`, indexed by child level.
    sum: Vec<f64>,
    /// Number of expansions folded into `sum`, indexed by child level.
    count: Vec<u32>,
    /// Multiplier applied to the summed gaps (`SearchOptions::descent_gap_scale`).
    scale: f32,
}

impl DescentGaps {
    fn new(root_level: u8, scale: f32) -> Self {
        let levels = root_level as usize;
        Self {
            sum: vec![0.0; levels],
            count: vec![0; levels],
            scale: if scale.is_finite() {
                scale.max(0.0)
            } else {
                0.0
            },
        }
    }

    /// Fold one expansion of a parent at `child_level + 1` into the estimate.
    #[inline]
    fn record(&mut self, child_level: u8, parent_dist: f32, child_dists: &[f32]) {
        let level = child_level as usize;
        if level >= self.sum.len() || !parent_dist.is_finite() {
            return;
        }
        let min_child = child_dists.iter().copied().fold(f32::INFINITY, f32::min);
        if min_child.is_finite() {
            self.sum[level] += f64::from(min_child - parent_dist);
            self.count[level] += 1;
        }
    }

    /// Mean non-negative gap for children at `child_level`.
    #[inline]
    fn gap(&self, child_level: usize) -> f32 {
        match self.count[child_level] {
            0 => 0.0,
            n => (self.sum[child_level] / f64::from(n)).max(0.0) as f32,
        }
    }

    /// Scaled offset added to the centroid distance of an internal node at `level` to predict
    /// the distance of its closest descendant leaf.
    #[inline]
    fn offset(&self, level: usize) -> f32 {
        (0..level.min(self.sum.len()))
            .map(|l| self.gap(l))
            .sum::<f32>()
            * self.scale
    }
}

/// Return `true` when an in-memory subtree summary proves the child cannot match.
#[inline]
fn pruned_child(
    summaries: &NodeSummaryCache,
    pruner: Option<&LeafAttrFilter>,
    child_id: NodeId,
) -> bool {
    let Some(filter) = pruner else {
        return false;
    };
    match summaries.get_ref(child_id) {
        Some(summary) => !filter.may_match(summary),
        None => false,
    }
}


#[inline]
fn internal_node(
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    node_id: NodeId,
) -> Result<&PackedInternalNode> {
    internal_cache.get(&node_id).ok_or_else(|| {
        TreeError::CorruptedData(format!("missing internal node {node_id} in cache"))
    })
}

#[inline]
pub(super) fn build_effective_mask_with_rowset(
    view: &LeafNodeView<'_>,
    seg_snap: &SegmentTableSnapshot,
    dropped: &roaring::RoaringBitmap,
    need_liveness_resolve: bool,
    row_lookup: Option<&FastRowSetLookup<'_>>,
    mask_buf: &mut Vec<u64>,
) -> (bool, bool) {
    view.copy_live_mask_into(mask_buf);
    let mut any_live = false;
    let mut saw_forwarded = false;
    for (w_idx, word_ref) in mask_buf.iter_mut().enumerate() {
        let mut bits = *word_ref;
        let mut out = bits;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w_idx << 6) | b;
            if slot >= view.slot_cap {
                out &= !(1u64 << b);
                continue;
            }
            let row = view.row_id(slot);
            let resolved_opt = if need_liveness_resolve {
                seg_snap
                    .resolve_row(row)
                    .filter(|r| !dropped.contains(r.seg()))
            } else {
                Some(row)
            };
            match resolved_opt {
                Some(resolved) if row_lookup.is_none_or(|lookup| lookup.contains(resolved)) => {
                    any_live = true;
                    if resolved != row {
                        saw_forwarded = true;
                    }
                }
                _ => {
                    out &= !(1u64 << b);
                }
            }
        }
        *word_ref = out;
    }
    (any_live, saw_forwarded)
}

/// Build `live_mask & liveness_mask(row_ids)` for `view` against `seg_snap`.
/// Returns `(any_live_slots, saw_forwarded_row)`.
#[inline]
pub(crate) fn build_effective_mask(
    view: &LeafNodeView<'_>,
    seg_snap: &SegmentTableSnapshot,
    dropped: &roaring::RoaringBitmap,
    mask_buf: &mut Vec<u64>,
) -> (bool, bool) {
    view.copy_live_mask_into(mask_buf);
    let mut any_live = false;
    let mut saw_forwarded = false;
    for (w_idx, word_ref) in mask_buf.iter_mut().enumerate() {
        let mut bits = *word_ref;
        let mut out = bits;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w_idx << 6) | b;
            if slot >= view.slot_cap {
                out &= !(1u64 << b);
                continue;
            }
            let row = view.row_id(slot);
            match seg_snap.resolve_row(row) {
                Some(resolved) if !dropped.contains(resolved.seg()) => {
                    any_live = true;
                    if resolved != row {
                        saw_forwarded = true;
                    }
                }
                _ => {
                    out &= !(1u64 << b);
                }
            }
        }
        *word_ref = out;
    }
    (any_live, saw_forwarded)
}

pub(super) fn resolve_and_dedup_forwarded(
    seg_snap: &SegmentTableSnapshot,
    dropped: &roaring::RoaringBitmap,
    candidates: &mut Vec<LeafCandidate>,
) {
    let mut write = 0usize;
    for read in 0..candidates.len() {
        let mut c = candidates[read];
        if let Some(resolved) = seg_snap.resolve_row(RowId(c.doc_id))
            && !dropped.contains(resolved.seg())
        {
            c.doc_id = resolved.raw();
            candidates[write] = c;
            write += 1;
        }
    }
    candidates.truncate(write);
    candidates.sort_unstable_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.dist.total_cmp(&b.dist))
    });
    candidates.dedup_by_key(|c| c.doc_id);
}

#[cfg(test)]
mod tests {
    use super::DescentGaps;

    #[test]
    fn descent_gaps_start_at_zero() {
        let gaps = DescentGaps::new(3, 1.0);
        assert_eq!(gaps.offset(1), 0.0);
        assert_eq!(gaps.offset(3), 0.0);
    }

    #[test]
    fn descent_gaps_average_and_accumulate_across_levels() {
        let mut gaps = DescentGaps::new(3, 1.0);
        gaps.record(0, 40.0, &[90.0, 80.0, 85.0]); // gap 40
        gaps.record(0, 50.0, &[70.0, 75.0]); // gap 20
        gaps.record(1, 30.0, &[35.0, 50.0]); // gap 5
        assert_eq!(gaps.offset(1), 30.0);
        assert_eq!(gaps.offset(2), 35.0);
        assert_eq!(gaps.offset(3), 35.0);
    }

    #[test]
    fn descent_gaps_clamp_negative_and_ignore_invalid() {
        let mut gaps = DescentGaps::new(2, 1.0);
        gaps.record(0, 10.0, &[4.0, 6.0]); // gap -6 -> clamped
        gaps.record(0, 10.0, &[]);
        gaps.record(0, f32::INFINITY, &[1.0]);
        gaps.record(5, 1.0, &[9.0]);
        assert_eq!(gaps.offset(1), 0.0);
        assert_eq!(gaps.offset(2), 0.0);
    }

    #[test]
    fn descent_gaps_scale_offsets() {
        let mut half = DescentGaps::new(2, 0.5);
        half.record(0, 40.0, &[80.0]);
        assert_eq!(half.offset(1), 20.0);

        let mut off = DescentGaps::new(2, f32::NAN);
        off.record(0, 40.0, &[80.0]);
        assert_eq!(off.offset(1), 0.0);

        let mut neg = DescentGaps::new(2, -1.0);
        neg.record(0, 40.0, &[80.0]);
        assert_eq!(neg.offset(1), 0.0);
    }
}
