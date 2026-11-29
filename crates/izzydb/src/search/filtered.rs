//! Filtered ANN search regimes.

use crate::filter_plan::{
    self, ColumnFilter, FilterPlan, FilterPlanTrace, FilteredSearchRegime, LeafAttrFilter,
};
use crate::fts_index::FtsIndex;
use crate::simd::LeafCandidate;
use izzydb_core::config::{DistanceMetric, NodeId, RowId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::metric::{prepare_vector_cow, search_distance_bytes, search_distances_batch};
use izzydb_core::rowset::{FastRowSetLookup, RowSet};
use izzydb_core::schema::CollectionSchema;
use izzydb_rabitq::{QueryScratch, RabitqQuantizer, pack_query_bits_into};
use izzydb_storage::codec::RowView;
use izzydb_storage::node::{AnnMeta, LeafNodeView, PackedInternalNode};
use izzydb_storage::storage::NodeSummaryCache;
use izzydb_storage::{LeafAttrView, SegmentTableSnapshot, Storage};
use std::collections::{BinaryHeap, HashMap};

use super::postings::PostingMembership;
use super::*;

/// Filtered approximate nearest neighbor search using the v3 `RowSet` planner:
/// - **Exact scan**: materialized sets with `<= exact_scan_threshold` rows
/// - **Masked traversal**: materialized sets with selectivity `<= 0.5`
/// - **Post-filter**: `Lazy` plans or high-selectivity (`> 0.5`) filters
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
    if opts.beam_width == 0 {
        return Err(TreeError::InvalidConfig("beam_width must be >= 1".into()));
    }
    filter.validate(schema)?;
    let q = prepare_vector_cow(query, config.dim, config.metric)?;
    if opts.k == 0 || meta.num_vectors == 0 {
        trace.regime = Some(FilteredSearchRegime::Empty);
        return Ok(Vec::new());
    }

    let total_leaves = leaf_parent.len().max(1);

    // Fixed-width inline scalar filters no longer need `cf_columns` or value-major postings on
    // the traversal path: evaluate the compiled predicate over each leaf's colocated columns and
    // prune subtrees whose in-memory summaries cannot match.
    let specs = storage.leaf_attr_specs();
    if let Some(leaf_filter) = LeafAttrFilter::new(schema, specs, filter) {
        let est = filter_plan::estimate_filter_with_trace(storage, schema, filter, fts_index, trace)?;
        if (est as usize) <= opts.exact_scan_threshold {
            match filter_plan::plan_filter_with_trace(storage, schema, filter, fts_index, trace)? {
                FilterPlan::Empty => {
                    trace.regime = Some(FilteredSearchRegime::Empty);
                    return Ok(Vec::new());
                }
                FilterPlan::Materialized(rowset) => {
                    if rowset.is_empty() {
                        trace.regime = Some(FilteredSearchRegime::Empty);
                        return Ok(Vec::new());
                    }
                    if rowset.len() as usize <= opts.exact_scan_threshold {
                        trace.regime = Some(FilteredSearchRegime::ExactScan);
                        return search_exact_rowset(
                            storage,
                            &q,
                            &rowset,
                            opts.k,
                            config.dim,
                            config.metric,
                        );
                    }
                }
                FilterPlan::All => {
                    trace.regime = Some(FilteredSearchRegime::Unfiltered);
                    return search(
                        storage,
                        internal_cache,
                        meta,
                        quantizer,
                        query,
                        opts,
                        config,
                    );
                }
                FilterPlan::Lazy { .. } => {}
            }
        }
        let s = (est as f64 / meta.num_vectors.max(1) as f64).clamp(1e-4, 1.0);
        if s <= 0.5 {
            trace.regime = Some(FilteredSearchRegime::MaskedTraversal);
            return search_masked_traversal(
                storage,
                internal_cache,
                meta,
                quantizer,
                &q,
                opts,
                None,
                Some(&leaf_filter),
                s,
                total_leaves,
                config,
            );
        }
        trace.regime = Some(FilteredSearchRegime::PostFilter);
        return search_post_filter(
            storage,
            internal_cache,
            meta,
            quantizer,
            schema,
            fts_index,
            &q,
            opts,
            None,
            None,
            Some(&leaf_filter),
            s,
            total_leaves,
            config,
        );
    }

    let plan = filter_plan::plan_filter_with_trace(storage, schema, filter, fts_index, trace)?;

    match plan {
        FilterPlan::All => {
            trace.regime = Some(FilteredSearchRegime::Unfiltered);
            search(
                storage,
                internal_cache,
                meta,
                quantizer,
                query,
                opts,
                config,
            )
        }
        FilterPlan::Empty => {
            trace.regime = Some(FilteredSearchRegime::Empty);
            Ok(Vec::new())
        }
        FilterPlan::Materialized(rowset) => {
            if rowset.is_empty() {
                trace.regime = Some(FilteredSearchRegime::Empty);
                return Ok(Vec::new());
            }
            if rowset.len() as usize <= opts.exact_scan_threshold {
                trace.regime = Some(FilteredSearchRegime::ExactScan);
                return search_exact_rowset(
                    storage,
                    &q,
                    &rowset,
                    opts.k,
                    config.dim,
                    config.metric,
                );
            }
            let s = (rowset.len() as f64 / meta.num_vectors.max(1) as f64).clamp(1e-6, 1.0);
            if s <= 0.5 {
                trace.regime = Some(FilteredSearchRegime::MaskedTraversal);
                search_masked_traversal(
                    storage,
                    internal_cache,
                    meta,
                    quantizer,
                    &q,
                    opts,
                    Some(&rowset),
                    None,
                    s,
                    total_leaves,
                    config,
                )
            } else {
                trace.regime = Some(FilteredSearchRegime::PostFilter);
                search_post_filter(
                    storage,
                    internal_cache,
                    meta,
                    quantizer,
                    schema,
                    fts_index,
                    &q,
                    opts,
                    None,
                    Some(&rowset),
                    None,
                    s,
                    total_leaves,
                    config,
                )
            }
        }
        FilterPlan::Lazy { residual, seed } => {
            if let Some(ref seed_rs) = seed
                && seed_rs.len() as usize <= opts.exact_scan_threshold
            {
                let snap = storage.segment_snapshot();
                let exact_rs = filter_plan::materialize_lazy(
                    storage,
                    schema,
                    fts_index,
                    &snap,
                    &residual,
                    Some(seed_rs),
                )?;
                if exact_rs.is_empty() {
                    trace.regime = Some(FilteredSearchRegime::Empty);
                    return Ok(Vec::new());
                }
                trace.regime = Some(FilteredSearchRegime::ExactScan);
                return search_exact_rowset(
                    storage,
                    &q,
                    &exact_rs,
                    opts.k,
                    config.dim,
                    config.metric,
                );
            }
            let est = trace.estimated_cardinality.max(1) as f64;
            let s = (est / meta.num_vectors.max(1) as f64).clamp(1e-4, 1.0);
            trace.regime = Some(FilteredSearchRegime::PostFilter);
            search_post_filter(
                storage,
                internal_cache,
                meta,
                quantizer,
                schema,
                fts_index,
                &q,
                opts,
                Some(&residual),
                seed.as_ref(),
                None,
                s,
                total_leaves,
                config,
            )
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
    let vec_slices = storage.multi_get_vectors_pinned(&sorted_rows)?;
    let expected_bytes = dim * 4;
    let mut exact = Vec::with_capacity(sorted_rows.len());
    let mut missing_rows: Vec<RowId> = Vec::new();
    for (&row_id, opt_slice) in sorted_rows.iter().zip(vec_slices.iter()) {
        match opt_slice.as_ref() {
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
    }
    if !missing_rows.is_empty() {
        let row_slices = storage.multi_get_row_bytes_pinned(&missing_rows)?;
        for (&row_id, opt_row) in missing_rows.iter().zip(row_slices.iter()) {
            let slice = opt_row.as_ref().ok_or_else(|| {
                TreeError::InvariantViolation(format!("row {row_id:?} missing in cf_rows"))
            })?;
            let view = RowView::parse(slice)?;
            if view.has_vector() {
                return Err(TreeError::CorruptedData(format!(
                    "missing vector {row_id:?} in cf_vectors"
                )));
            }
        }
    }
    select_top_k(&mut exact, k, cmp_dist_row);
    Ok(exact)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search_masked_traversal(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    q: &[f32],
    opts: SearchOptions,
    rowset: Option<&RowSet>,
    leaf_filter: Option<&LeafAttrFilter>,
    selectivity: f64,
    total_leaves: usize,
    config: &TreeConfig,
) -> Result<Vec<(RowId, f32)>> {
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
        rabitq_words,
        metric: config.metric,
    };

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let default_max = ((opts.beam_width as f64 / selectivity * 1.5).ceil() as usize)
        .clamp(opts.beam_width, total_leaves.max(opts.beam_width));
    let max_expanded = opts
        .max_expanded_leaves
        .unwrap_or(default_max)
        .max(opts.beam_width);

    let seg_snap = storage.segment_snapshot();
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
    let mut traversal = StagedTraversal::new(
        meta.root_id,
        meta.root_level,
        opts.beam_width,
        max_expanded,
        opts.descent_gap_scale,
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
                &seg_snap,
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
                if !and_leaf_attr_mask(&attr_view, filter, &mut mask_buf) {
                    continue;
                }
            }
            any_forwarded |= leaf_forwarded;
            score_leaf_view(&view, Some(&mask_buf), &mut score_ctx, &mut candidates);
        }

        if (candidates.len() >= target && probed_leaves >= opts.beam_width)
            || traversal.is_exhausted()
            || probed_leaves >= max_expanded
        {
            break;
        }
        batch_target = batch_target.saturating_mul(2);
    }

    if any_forwarded {
        resolve_and_dedup_forwarded(&seg_snap, &dropped, &mut candidates);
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

#[allow(clippy::too_many_arguments)]
pub(super) fn search_post_filter(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    schema: &CollectionSchema,
    fts_index: &FtsIndex,
    q: &[f32],
    opts: SearchOptions,
    residual: Option<&Filter>,
    seed: Option<&RowSet>,
    leaf_filter: Option<&LeafAttrFilter>,
    selectivity: f64,
    total_leaves: usize,
    config: &TreeConfig,
) -> Result<Vec<(RowId, f32)>> {
    let residual = residual.filter(|_| leaf_filter.is_none());
    let mut posting_membership = match residual {
        Some(filter) => PostingMembership::for_filter(schema, filter)?,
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
        rabitq_words,
        metric: config.metric,
    };

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let default_max = ((opts.beam_width as f64 / selectivity * 1.5).ceil() as usize)
        .clamp(opts.beam_width, total_leaves.max(opts.beam_width));
    let max_expanded = opts
        .max_expanded_leaves
        .unwrap_or(default_max)
        .max(opts.beam_width);

    let seg_snap = storage.segment_snapshot();
    let dropped = storage.dropped_segments_snapshot();
    let need_liveness = !seg_snap.has_deletes_or_forwarding.is_empty() || !dropped.is_empty();
    let seed_lookup = seed.map(FastRowSetLookup::new);
    let pruner = leaf_filter.filter(|f| opts.summary_pruning && f.can_prune_summaries());
    let summary_guard = storage.node_summaries_guard();

    let mut probed_leaves = 0usize;
    let mut batch_target = opts.beam_width;
    let mut verified: Vec<LeafCandidate> = Vec::with_capacity(target.max(opts.beam_width * 16));
    let mut batch_leaves: Vec<NodeId> = Vec::new();
    let mut batch_cands: Vec<LeafCandidate> = Vec::new();
    let mut mask_buf: Vec<u64> = Vec::new();
    let column_filter = if posting_membership.is_none() {
        residual.and_then(|filter| ColumnFilter::new(schema, filter))
    } else {
        None
    };
    let mut traversal = StagedTraversal::new(
        meta.root_id,
        meta.root_level,
        opts.beam_width,
        max_expanded,
        opts.descent_gap_scale,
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
                    &seg_snap,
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
                    if !and_leaf_attr_mask(&attr_view, filter, &mut mask_buf) {
                        continue;
                    }
                }
                batch_forwarded |= leaf_forwarded;
                score_leaf_view(&view, Some(&mask_buf), &mut score_ctx, &mut batch_cands);
            }
        }

        if batch_forwarded {
            resolve_and_dedup_forwarded(&seg_snap, &dropped, &mut batch_cands);
        }

        if let Some(postings) = &mut posting_membership {
            postings.retain_matches(storage, &mut batch_cands)?;
            verified.extend_from_slice(&batch_cands);
        } else if let Some(res_filter) = residual {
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
                    && let Some(matches) = filter.match_candidates(storage, &seg_snap, &rows_buf)?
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
                        storage,
                        schema,
                        fts_index,
                        res_filter,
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
    storage: &Storage,
    schema: &CollectionSchema,
    fts_index: &FtsIndex,
    res_filter: &Filter,
    chunk: &[(RowId, LeafCandidate)],
    rows: &[RowId],
    verified: &mut Vec<LeafCandidate>,
) -> Result<()> {
    if crate::detached::filter_mentions_detached(schema, res_filter) {
        let flags =
            crate::detached::filter_rows_mixed_batch(storage, schema, fts_index, res_filter, rows)?;
        for (&(_, cand), ok) in chunk.iter().zip(flags) {
            if ok {
                verified.push(cand);
            }
        }
    } else {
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
/// let mut traversal = StagedTraversal::new(meta.root_id, meta.root_level, 8, 128, 0.5);
/// traversal.seed_leaves(&summaries, &internal_cache, q, dim, metric, pruner)?;
/// traversal.take_leaves(8, 128, &mut out, &summaries, &internal_cache, q, dim, metric, pruner)?;
/// ```
pub(super) struct StagedTraversal {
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
}

impl StagedTraversal {
    pub(super) fn new(
        root_id: NodeId,
        root_level: u8,
        beam_width: usize,
        max_expanded: usize,
        gap_scale: f32,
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
            for &(node_id, parent_dist) in &frontier {
                let node = internal_node(internal_cache, node_id)?;
                search_distances_batch(metric, q, &node.child_centroids, dim, &mut self.dists);
                // The root has no real distance (it is seeded with 0.0), so it carries no gap.
                if node_id != self.root_id {
                    self.gaps.record(child_level, parent_dist, &self.dists);
                }
                for (&child_id, &dist) in node.child_ids.iter().zip(self.dists.iter()) {
                    if pruned_child(summaries, pruner, child_id) {
                        continue;
                    }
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
            }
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
        let node = internal_node(internal_cache, item.node_id)?;
        search_distances_batch(metric, q, &node.child_centroids, dim, &mut self.dists);
        self.gaps.record(child_level, item.dist, &self.dists);
        for (&child_id, &dist) in node.child_ids.iter().zip(self.dists.iter()) {
            if pruned_child(summaries, pruner, child_id) {
                continue;
            }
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

/// Intersect `mask_buf` with the leaf's colocated scalar predicate. Returns `true` when any
/// slot survives.
pub(super) fn and_leaf_attr_mask(
    view: &LeafAttrView<'_>,
    filter: &LeafAttrFilter,
    mask_buf: &mut [u64],
) -> bool {
    let mut any = false;
    let slot_cap = view.slot_cap();
    for (w_idx, word_ref) in mask_buf.iter_mut().enumerate() {
        let mut bits = *word_ref;
        let mut out = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w_idx << 6) | bit;
            if slot < slot_cap && filter.eval(view, slot) {
                out |= 1u64 << bit;
                any = true;
            }
        }
        *word_ref = out;
    }
    any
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
