//! Unfiltered ANN search.

use crate::simd::LeafCandidate;
use izzydb_core::config::{DistanceMetric, NodeId, RowId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::{prepare_vector_cow, search_distance, search_distances_batch};
use izzydb_rabitq::{QueryScratch, RabitqQuantizer, pack_query_bits_into};
use izzydb_storage::node::{AnnMeta, CentroidGraph, FlatCentroidTree, FlatNodeView, LeafNodeView, PackedInternalNode};
use izzydb_storage::{SegmentTableSnapshot, Storage};
use std::collections::HashMap;

use super::score::RoutingQuery;
use super::*;

/// Unfiltered approximate nearest neighbor search using in-memory beam traversal,
/// batched zero-copy RaBitQ leaf scanning with effective-slot liveness masking,
/// and optional batched full-vector reranking over `RowId`s.
pub fn search(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    query: &[f32],
    opts: SearchOptions,
    config: &TreeConfig,
) -> Result<Vec<(RowId, f32)>> {
    search_at_impl(
        storage,
        &storage.segment_snapshot(),
        internal_cache,
        None,
        None,
        meta,
        0,
        quantizer,
        query,
        opts,
        config,
        None,
    )
}

/// [`search`] against an already captured segment snapshot, with an explicit leaf count
/// estimate for `auto_nprobe`, an optional flat centroid arena, and an optional centroid
/// graph for leaf routing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_at(
    storage: &Storage,
    seg_snap: &SegmentTableSnapshot,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    flat_tree: Option<&FlatCentroidTree>,
    centroid_graph: Option<&CentroidGraph>,
    meta: &AnnMeta,
    leaf_count: usize,
    quantizer: &RabitqQuantizer,
    query: &[f32],
    opts: SearchOptions,
    config: &TreeConfig,
    profile: Option<&mut AnnSearchProfile>,
) -> Result<Vec<(RowId, f32)>> {
    search_at_impl(
        storage,
        seg_snap,
        internal_cache,
        flat_tree,
        centroid_graph,
        meta,
        leaf_count,
        quantizer,
        query,
        opts,
        config,
        profile,
    )
}

/// Estimate the leaf count from tree metadata when the caller does not know it exactly:
/// `num_vectors / avg_leaf_size` with `avg_leaf_size = (min_leaf_size + max_leaf_size) / 2`.
pub(super) fn estimate_leaf_count(meta: &AnnMeta, config: &TreeConfig) -> usize {
    if meta.root_level == 0 {
        return 1;
    }
    let avg_leaf = ((config.min_leaf_size + config.max_leaf_size) / 2).max(1) as f64;
    ((meta.num_vectors as f64 / avg_leaf).ceil() as usize).max(1)
}

/// Average internal fanout estimate from the tree shape: `nlist^(1 / root_level)`.
pub(crate) fn estimate_avg_internal_fanout(nlist: usize, root_level: u8) -> usize {
    if root_level == 0 || nlist <= 1 {
        return nlist.max(1);
    }
    let v = (nlist as f64).powf(1.0 / root_level as f64).round() as usize;
    v.max(2)
}

#[allow(clippy::too_many_arguments)]
fn search_at_impl(
    storage: &Storage,
    seg_snap: &SegmentTableSnapshot,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    flat_tree: Option<&FlatCentroidTree>,
    centroid_graph: Option<&CentroidGraph>,
    meta: &AnnMeta,
    leaf_count: usize,
    quantizer: &RabitqQuantizer,
    query: &[f32],
    opts: SearchOptions,
    config: &TreeConfig,
    mut profile: Option<&mut AnnSearchProfile>,
) -> Result<Vec<(RowId, f32)>> {
    if opts.beam_width == 0 {
        return Err(TreeError::InvalidConfig("beam_width must be >= 1".into()));
    }
    let q = prepare_vector_cow(query, config.dim, config.metric)?;
    if opts.k == 0 || meta.num_vectors == 0 {
        return Ok(Vec::new());
    }

    let dim = config.dim;
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let inv_sqrt_padded_dim = quantizer.inv_sqrt_padded_dim();

    let nlist = if leaf_count > 0 {
        leaf_count
    } else {
        estimate_leaf_count(meta, config)
    };
    let nprobe = opts.resolved_nprobe(nlist);
    let avg_fanout = estimate_avg_internal_fanout(nlist, meta.root_level);
    let internal_beam = opts.resolved_internal_beam(nprobe, avg_fanout);

    let routing_start = profile.as_ref().map(|_| std::time::Instant::now());
    // --- Leaf selection: centroid graph, flat/tree traversal, or root leaf. ---
    // A stale graph (e.g. persisted sidecar surviving an interrupted invalidation)
    // can name deleted leaves; those queries fall back to tree traversal below
    // instead of failing with a missing-leaf corruption error.
    let mut leaves_by_dist: Vec<(NodeId, f32)> = Vec::new();
    let mut used_graph = false;
    if meta.root_level == 0 {
        leaves_by_dist.push((meta.root_id, 0.0));
    } else if opts.use_centroid_graph
        && let Some(graph) = centroid_graph
        && !graph.is_empty()
    {
        let ef = (nprobe * 3 / 2).max(128);
        leaves_by_dist = graph.search(&q, nprobe, ef, config.metric);
        if leaves_by_dist.is_empty() {
            return Err(TreeError::CorruptedData(
                "centroid graph search returned no leaves".into(),
            ));
        }
        used_graph = true;
    } else {
        leaves_by_dist = traverse_tree_leaves(
            storage,
            internal_cache,
            flat_tree,
            meta,
            quantizer,
            &q,
            &opts,
            config,
            nprobe,
            internal_beam,
            dim,
        )?;
    }

    // SPANN-style centroid distance pruning (non-negative metrics only).
    apply_centroid_prune(&mut leaves_by_dist, &opts, config.metric, nprobe);
    if let (Some(start), Some(p)) = (routing_start, profile.as_deref_mut()) {
        p.routing_ns += start.elapsed().as_nanos() as u64;
        p.leaves_routed = leaves_by_dist.len();
        p.used_centroid_graph = used_graph;
    }

    let dropped = storage.dropped_segments_snapshot();
    let need_liveness_mask = !seg_snap.has_deletes_or_forwarding.is_empty() || !dropped.is_empty();

    let mut scratch = QueryScratch::new(padded_dim, rabitq_words);
    quantizer.rotate_into(&q, &mut scratch.rot_q);

    let dot_q_meta = if config.metric == DistanceMetric::DotProduct {
        Some(pack_query_bits_into(&scratch.rot_q, &mut scratch.planes))
    } else {
        None
    };

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let mut score_ctx = LeafScoreContext {
        q: &q,
        scratch: &mut scratch,
        dot_q_meta,
        inv_sqrt_padded_dim,
        padded_dim,
        rabitq_words,
        metric: config.metric,
        prune_threshold: None,
    };
    let mut candidates: Vec<LeafCandidate> =
        Vec::with_capacity(leaves_by_dist.len().min(1024) * config.max_leaf_size);
    let mut live_mask_buf: Vec<u64> = Vec::new();
    let mut any_forwarded = false;

    let mut graph_stale = false;
    let adaptive = opts.adaptive_probing && nprobe > 32 && leaves_by_dist.len() > 32;
    if adaptive {
        let patience = opts.adaptive_probing_patience;
        let min_wait = (nprobe / 16).max(16);
        let mut leaves_scanned = 0usize;
        let mut last_improved_leaf = 0usize;
        let mut prev_kth: Option<f32> = None;
        let mut wave_start = 0usize;
        let mut wave_size = 32usize;
        while wave_start < leaves_by_dist.len() {
            let wave_end = (wave_start + wave_size).min(leaves_by_dist.len());
            let mut wave_ids: Vec<NodeId> =
                leaves_by_dist[wave_start..wave_end].iter().map(|&(id, _)| id).collect();
            wave_ids.sort_unstable();
            wave_ids.dedup();
            if !score_leaf_ids(
                storage,
                seg_snap,
                &dropped,
                need_liveness_mask,
                &wave_ids,
                dim,
                padded_dim,
                rabitq_words,
                &mut score_ctx,
                &mut candidates,
                &mut live_mask_buf,
                &mut any_forwarded,
                target,
                used_graph,
                profile.as_deref_mut(),
            )? {
                graph_stale = true;
                break;
            }
            leaves_scanned += wave_end - wave_start;
            if candidates.len() >= target && target > 0 {
                let kth = target_kth_dist(&candidates, target);
                if prev_kth.is_none_or(|p| kth < p) {
                    last_improved_leaf = leaves_scanned;
                    prev_kth = Some(kth);
                }
                score_ctx.prune_threshold = Some(kth);
            }
            if leaves_scanned >= min_wait
                && candidates.len() >= target
                && leaves_scanned.saturating_sub(last_improved_leaf)
                    > (patience * last_improved_leaf.max(1) as f32).ceil() as usize
            {
                break;
            }
            wave_start = wave_end;
            wave_size = wave_size.saturating_mul(2);
        }
    } else {
        let mut leaf_ids: Vec<NodeId> = leaves_by_dist.iter().map(|&(id, _)| id).collect();
        leaf_ids.sort_unstable();
        leaf_ids.dedup();
        graph_stale = !score_leaf_ids(
            storage,
            seg_snap,
            &dropped,
            need_liveness_mask,
            &leaf_ids,
            dim,
            padded_dim,
            rabitq_words,
            &mut score_ctx,
            &mut candidates,
            &mut live_mask_buf,
            &mut any_forwarded,
            target,
            used_graph,
            profile.as_deref_mut(),
        )?;
    }

    if graph_stale {
        // The centroid graph named a leaf that no longer exists (stale snapshot):
        // discard partial candidates, re-route through the tree (the source of
        // truth), and score those leaves with missing leaves treated as corruption.
        candidates.clear();
        any_forwarded = false;
        score_ctx.prune_threshold = None;
        let fallback_routing_start = profile.as_ref().map(|_| std::time::Instant::now());
        leaves_by_dist = traverse_tree_leaves(
            storage,
            internal_cache,
            flat_tree,
            meta,
            quantizer,
            &q,
            &opts,
            config,
            nprobe,
            internal_beam,
            dim,
        )?;
        apply_centroid_prune(&mut leaves_by_dist, &opts, config.metric, nprobe);
        if let (Some(start), Some(p)) = (fallback_routing_start, profile.as_deref_mut()) {
            p.routing_ns += start.elapsed().as_nanos() as u64;
            p.leaves_routed = leaves_by_dist.len();
            p.graph_fell_back = true;
        }
        let mut leaf_ids: Vec<NodeId> = leaves_by_dist.iter().map(|&(id, _)| id).collect();
        leaf_ids.sort_unstable();
        leaf_ids.dedup();
        let _ = score_leaf_ids(
            storage,
            seg_snap,
            &dropped,
            need_liveness_mask,
            &leaf_ids,
            dim,
            padded_dim,
            rabitq_words,
            &mut score_ctx,
            &mut candidates,
            &mut live_mask_buf,
            &mut any_forwarded,
            target,
            false,
            profile.as_deref_mut(),
        )?;
    }

    let dedup_start = profile.as_ref().map(|_| std::time::Instant::now());
    if let Some(p) = profile.as_deref_mut() {
        p.candidates_after_scan = candidates.len();
    }
    if any_forwarded {
        resolve_and_dedup_forwarded(seg_snap, &dropped, &mut candidates);
    }
    dedup_candidates(&mut candidates);
    if let (Some(start), Some(p)) = (dedup_start, profile.as_deref_mut()) {
        p.dedup_ns += start.elapsed().as_nanos() as u64;
        p.candidates_after_dedup = candidates.len();
    }

    let rerank_start = profile.as_ref().map(|_| std::time::Instant::now());
    let mut exact_read = 0usize;
    let result = if profile.is_some() {
        finalize_candidates_counted(
            storage,
            &q,
            candidates,
            opts.k,
            opts.rerank_candidates,
            dim,
            config.metric,
            Some(&mut exact_read),
        )
    } else {
        finalize_candidates(
            storage,
            &q,
            candidates,
            opts.k,
            opts.rerank_candidates,
            dim,
            config.metric,
        )
    };
    if let (Some(start), Some(p)) = (rerank_start, profile) {
        p.rerank_ns += start.elapsed().as_nanos() as u64;
        p.exact_vectors_read = exact_read;
    }
    result
}

fn view_centroids<'a>(view: FlatNodeView<'a>, dim: usize) -> &'a [f32] {
    let n = view.child_count();
    let start = view.slice.child_start * dim;
    &view.tree.child_centroids[start..start + n * dim]
}

/// Distance of the `target`-th smallest estimated candidate distance (1-based `target`).
fn target_kth_dist(candidates: &[LeafCandidate], target: usize) -> f32 {
    debug_assert!(candidates.len() >= target && target > 0);
    let mut dists: Vec<f32> = candidates.iter().map(|c| c.dist).collect();
    dists.select_nth_unstable_by(target - 1, |a, b| a.total_cmp(b));
    dists[target - 1]
}

/// Prune the candidate pool to the top-`bound` by estimated distance plus any candidate whose
/// lower bound beats `threshold` (keeps the pool bounded during long scans).
fn prune_candidate_pool(candidates: &mut Vec<LeafCandidate>, bound: usize, threshold: f32) {
    if bound == 0 || candidates.len() <= bound {
        return;
    }
    candidates.select_nth_unstable_by(bound - 1, cmp_cand_dist_id);
    let mut tail = candidates.split_off(bound);
    tail.retain(|c| c.lower_bound <= threshold);
    candidates.append(&mut tail);
}

/// Score the given leaves into `candidates`. Returns `Ok(false)` without scoring
/// further when a requested leaf blob is missing and `allow_missing` is set (the
/// stale-centroid-graph signal: the caller falls back to tree traversal); otherwise
/// a missing leaf is `CorruptedData`.
#[allow(clippy::too_many_arguments)]
fn score_leaf_ids(
    storage: &Storage,
    seg_snap: &SegmentTableSnapshot,
    dropped: &roaring::RoaringBitmap,
    need_liveness_mask: bool,
    leaf_ids: &[NodeId],
    dim: usize,
    padded_dim: usize,
    rabitq_words: usize,
    score_ctx: &mut LeafScoreContext<'_>,
    candidates: &mut Vec<LeafCandidate>,
    live_mask_buf: &mut Vec<u64>,
    any_forwarded: &mut bool,
    target: usize,
    allow_missing: bool,
    mut profile: Option<&mut AnnSearchProfile>,
) -> Result<bool> {
    if let Some(p) = profile.as_deref_mut() {
        p.leaves_probed += leaf_ids.len();
    }
    let io_start = profile.as_ref().map(|_| std::time::Instant::now());
    let leaf_slices = storage.multi_get_leaf_nodes_pinned(leaf_ids)?;
    if let (Some(start), Some(p)) = (io_start, profile.as_deref_mut()) {
        p.leaf_io_ns += start.elapsed().as_nanos() as u64;
    }
    let scan_start = profile.as_ref().map(|_| std::time::Instant::now());
    for (leaf_id, opt_slice) in leaf_ids.iter().copied().zip(leaf_slices.iter()) {
        let Some(slice) = opt_slice.as_ref() else {
            if allow_missing {
                if let (Some(start), Some(p)) = (scan_start, profile.as_deref_mut()) {
                    p.leaf_scan_ns += start.elapsed().as_nanos() as u64;
                }
                return Ok(false);
            }
            return Err(TreeError::CorruptedData(format!(
                "missing leaf blob for leaf {leaf_id}"
            )));
        };
        let view = LeafNodeView::parse(slice, dim, padded_dim, rabitq_words)?;
        if view.live_count == 0 {
            continue;
        }
        if !need_liveness_mask {
            let allowed_slots = if view.has_tombstones() {
                view.copy_live_mask_into(live_mask_buf);
                Some(live_mask_buf.as_slice())
            } else {
                None
            };
            score_leaf_view(&view, allowed_slots, score_ctx, candidates);
        } else {
            let (any_live, leaf_forwarded) =
                build_effective_mask(&view, seg_snap, dropped, live_mask_buf);
            if !any_live {
                continue;
            }
            *any_forwarded |= leaf_forwarded;
            score_leaf_view(&view, Some(live_mask_buf), score_ctx, candidates);
        }
        // Maintain the leaf-level lower-bound prune threshold from the running pool.
        if target > 0 && candidates.len() >= target {
            let kth = target_kth_dist(candidates, target);
            score_ctx.prune_threshold = Some(kth);
            prune_candidate_pool(candidates, target.saturating_mul(4).max(target), kth);
        }
    }
    if let (Some(start), Some(p)) = (scan_start, profile) {
        p.leaf_scan_ns += start.elapsed().as_nanos() as u64;
    }
    Ok(true)
}

/// SPANN-style centroid distance pruning over a distance-sorted leaf list
/// (non-negative metrics only): keep a minimum floor of probes, then drop leaves
/// whose centroid distance exceeds `(1 + eps) * d_0`.
fn apply_centroid_prune(
    leaves_by_dist: &mut Vec<(NodeId, f32)>,
    opts: &SearchOptions,
    metric: DistanceMetric,
    nprobe: usize,
) {
    if let Some(eps) = opts.centroid_prune_eps
        && metric != DistanceMetric::DotProduct
        && !leaves_by_dist.is_empty()
    {
        let min_probes = (nprobe / 16).max(16).min(leaves_by_dist.len());
        let d0 = leaves_by_dist[0].1;
        let cutoff = (1.0 + eps) * d0;
        let mut kept: Vec<(NodeId, f32)> = Vec::with_capacity(leaves_by_dist.len());
        for (i, &(id, d)) in leaves_by_dist.iter().enumerate() {
            if i < min_probes || d <= cutoff {
                kept.push((id, d));
            }
        }
        *leaves_by_dist = kept;
    }
}

/// Level-by-level tree traversal (flat arena when available, hash cache otherwise)
/// returning the top-`nprobe` leaves by exact centroid distance. This is the source
/// of truth for leaf routing and the fallback when a centroid graph is stale.
#[allow(clippy::too_many_arguments)]
fn traverse_tree_leaves(
    storage: &Storage,
    internal_cache: &HashMap<NodeId, PackedInternalNode>,
    flat_tree: Option<&FlatCentroidTree>,
    meta: &AnnMeta,
    quantizer: &RabitqQuantizer,
    q: &[f32],
    opts: &SearchOptions,
    config: &TreeConfig,
    nprobe: usize,
    internal_beam: usize,
    dim: usize,
) -> Result<Vec<(NodeId, f32)>> {
    let routing_query = RoutingQuery::prepare(storage, quantizer, q, config.metric, meta.root_level);
    let mut frontier: Vec<(NodeId, f32)> = Vec::with_capacity(internal_beam.max(1));
    frontier.push((meta.root_id, 0.0));
    let mut next: Vec<(NodeId, f32)> = Vec::new();
    let mut dists: Vec<f32> = Vec::new();
    let mut approx_children: Vec<LeafCandidate> = Vec::new();
    let mut routing_candidates: Vec<(usize, usize, f32)> = Vec::new();
    let mut level = meta.root_level;

    while level > 0 {
        let level_keep = if level == 1 { nprobe } else { internal_beam };
        let rerank_cap = opts.routing_rerank_cap(level_keep);
        next.clear();
        routing_candidates.clear();
        // Flat-arena views for this level's frontier (when available).
        let mut flat_frontier: Vec<Option<FlatNodeView<'_>>> = Vec::with_capacity(frontier.len());
        let mut hash_frontier: Vec<Option<&PackedInternalNode>> = Vec::with_capacity(frontier.len());
        for &(node_id, _) in &frontier {
            match flat_tree.and_then(|t| t.get(node_id)) {
                Some(view) => {
                    let parent_idx = flat_frontier.len();
                    flat_frontier.push(Some(view));
                    hash_frontier.push(None);
                    if let Some(rq) = &routing_query
                        && rq.score_node_flat(view, &mut approx_children)
                    {
                        routing_candidates.extend(
                            approx_children
                                .iter()
                                .map(|c| (parent_idx, c.doc_id as usize, c.dist)),
                        );
                    } else {
                        search_distances_batch(config.metric, q, view_centroids(view, dim), dim, &mut dists);
                        next.extend(view.child_ids().iter().copied().zip(dists.iter().copied()));
                    }
                }
                None => {
                    let node = internal_cache.get(&node_id).ok_or_else(|| {
                        TreeError::CorruptedData(format!("missing internal node {node_id} in cache"))
                    })?;
                    let parent_idx = flat_frontier.len();
                    flat_frontier.push(None);
                    hash_frontier.push(Some(node));
                    if let Some(rq) = &routing_query
                        && rq.score_node(node, &mut approx_children)
                    {
                        routing_candidates.extend(
                            approx_children
                                .iter()
                                .map(|c| (parent_idx, c.doc_id as usize, c.dist)),
                        );
                    } else {
                        search_distances_batch(config.metric, q, &node.child_centroids, dim, &mut dists);
                        next.extend(node.child_ids.iter().copied().zip(dists.iter().copied()));
                    }
                }
            }
        }
        if !routing_candidates.is_empty() {
            if routing_candidates.len() > rerank_cap && rerank_cap > 0 {
                let nth = rerank_cap - 1;
                routing_candidates.select_nth_unstable_by(nth, |a, b| {
                    a.2.total_cmp(&b.2)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });
                routing_candidates.truncate(rerank_cap);
            }
            for &(parent_idx, child_idx, _) in &routing_candidates {
                if let Some(view) = flat_frontier[parent_idx] {
                    let exact = search_distance(config.metric, q, view.child_centroid(child_idx, dim));
                    next.push((view.child_ids()[child_idx], exact));
                } else if let Some(parent) = hash_frontier[parent_idx] {
                    let exact = search_distance(
                        config.metric,
                        q,
                        parent.child_centroid(child_idx, dim),
                    );
                    next.push((parent.child_ids[child_idx], exact));
                }
            }
        }
        select_top_k(&mut next, level_keep, cmp_node_dist_id);
        if next.is_empty() {
            return Err(TreeError::CorruptedData(format!(
                "internal frontier empty during search at level {level}"
            )));
        }
        std::mem::swap(&mut frontier, &mut next);
        level -= 1;
    }
    Ok(frontier)
}
