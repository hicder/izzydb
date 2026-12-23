//! Unfiltered ANN search.

use crate::simd::LeafCandidate;
use izzydb_core::config::{DistanceMetric, NodeId, RowId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::{
    prepare_vector_cow, search_distance, search_distances_batch, search_distances_batch_f16,
};
use izzydb_rabitq::{QueryScratch, RabitqQuantizer};
use izzydb_storage::node::{AnnMeta, CentroidGraph, FlatCentroidTree, FlatNodeView, LeafNodeView, PackedInternalNode};
use izzydb_storage::{DBPinnableSlice, SegmentTableSnapshot, Storage};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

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

    let target = opts.rerank_candidates.unwrap_or(opts.k).max(opts.k);
    let mut tracker = KthTracker::new(target);
    let mut score_ctx = LeafScoreContext {
        q: &q,
        scratch: &mut scratch,
        inv_sqrt_padded_dim,
        dim,
        padded_dim,
        rabitq_words,
        metric: config.metric,
        prune_threshold: None,
        code_buf: Vec::with_capacity(rabitq_words),
        ex_code_buf: Vec::with_capacity(rabitq_words),
        slot_hits: Vec::new(),
    };
    let initial_candidates_cap = target
        .saturating_mul(8)
        .max(config.max_leaf_size)
        .min(4096)
        .min(leaves_by_dist.len().saturating_mul(config.max_leaf_size));
    let mut candidates: Vec<LeafCandidate> = Vec::with_capacity(initial_candidates_cap);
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
            let wave_ids: Vec<NodeId> = leaves_by_dist[wave_start..wave_end]
                .iter()
                .map(|&(id, _)| id)
                .collect();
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
                &mut tracker,
                used_graph,
                profile.as_deref_mut(),
            )? {
                graph_stale = true;
                break;
            }
            leaves_scanned += wave_end - wave_start;
            let kth = tracker.kth();
            if let Some(kth) = kth {
                if prev_kth.is_none_or(|p| kth < p) {
                    last_improved_leaf = leaves_scanned;
                    prev_kth = Some(kth);
                }
                score_ctx.prune_threshold = Some(kth);
            }
            if leaves_scanned >= min_wait
                && kth.is_some()
                && leaves_scanned.saturating_sub(last_improved_leaf)
                    > (patience * last_improved_leaf.max(1) as f32).ceil() as usize
            {
                break;
            }
            wave_start = wave_end;
            wave_size = wave_size.saturating_mul(2);
        }
    } else {
        let leaf_ids: Vec<NodeId> = leaves_by_dist.iter().map(|&(id, _)| id).collect();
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
            &mut tracker,
            used_graph,
            profile.as_deref_mut(),
        )?;
    }

    if graph_stale {
        // The centroid graph named a leaf that no longer exists (stale snapshot):
        // discard partial candidates, re-route through the tree (the source of
        // truth), and score those leaves with missing leaves treated as corruption.
        candidates.clear();
        tracker.clear();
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
        let leaf_ids: Vec<NodeId> = leaves_by_dist.iter().map(|&(id, _)| id).collect();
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
            &mut tracker,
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
    let mut vector_chunks_read = 0usize;
    let result = if profile.is_some() {
        finalize_candidates_counted(
            storage,
            Some(seg_snap),
            &q,
            candidates,
            opts.k,
            opts.rerank_candidates,
            dim,
            config.metric,
            Some(&mut exact_read),
            Some(&mut vector_chunks_read),
            true,
        )
    } else {
        finalize_candidates_counted(
            storage,
            Some(seg_snap),
            &q,
            candidates,
            opts.k,
            opts.rerank_candidates,
            dim,
            config.metric,
            None,
            None,
            true,
        )
    };
    if let (Some(start), Some(p)) = (rerank_start, profile) {
        p.rerank_ns += start.elapsed().as_nanos() as u64;
        p.exact_vectors_read = exact_read;
        p.vector_chunks_read = vector_chunks_read;
    }
    result
}

fn view_centroids<'a>(view: FlatNodeView<'a>, dim: usize) -> &'a [f32] {
    let n = view.child_count();
    let start = view.slice.child_start * dim;
    &view.tree.child_centroids[start..start + n * dim]
}

/// Fixed-capacity max-heap of the `target` smallest candidate distances seen so far.
///
/// Linear-scan leaf scoring pushes each leaf's newly appended candidates once; [`KthTracker::kth`]
/// then yields the running `target`-th smallest estimated distance in O(1) without partitioning
/// or allocating the candidate pool per leaf.
struct KthTracker {
    target: usize,
    max_heap: Vec<f32>,
}

impl KthTracker {
    fn new(target: usize) -> Self {
        Self {
            target,
            max_heap: Vec::with_capacity(target.min(4096)),
        }
    }

    fn clear(&mut self) {
        self.max_heap.clear();
    }

    #[inline]
    fn push(&mut self, dist: f32) {
        if self.target == 0 {
            return;
        }
        if self.max_heap.len() < self.target {
            let idx = self.max_heap.len();
            self.max_heap.push(dist);
            sift_up(&mut self.max_heap, idx);
        } else if dist.total_cmp(&self.max_heap[0]) == Ordering::Less {
            self.max_heap[0] = dist;
            sift_down(&mut self.max_heap, 0);
        }
    }

    #[inline]
    fn kth(&self) -> Option<f32> {
        if self.target > 0 && self.max_heap.len() == self.target {
            Some(self.max_heap[0])
        } else {
            None
        }
    }
}

#[inline]
fn sift_up(heap: &mut [f32], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) / 2;
        if heap[idx].total_cmp(&heap[parent]) == Ordering::Greater {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn sift_down(heap: &mut [f32], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut largest = left;
        if right < len && heap[right].total_cmp(&heap[left]) == Ordering::Greater {
            largest = right;
        }
        if heap[largest].total_cmp(&heap[idx]) == Ordering::Greater {
            heap.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

/// Score a fetched wave of leaves in centroid-distance order (`scan_order` indexes into
/// `sorted_leaf_ids` / `leaf_slices`), updating `tracker` and `score_ctx.prune_threshold`.
/// Returns `Ok(false)` if a leaf blob is missing and `allow_missing` is set.
#[allow(clippy::too_many_arguments)]
fn scan_leaf_wave(
    seg_snap: &SegmentTableSnapshot,
    dropped: &roaring::RoaringBitmap,
    need_liveness_mask: bool,
    sorted_leaf_ids: &[NodeId],
    leaf_slices: &[Option<DBPinnableSlice<'_>>],
    scan_order: &[usize],
    dim: usize,
    padded_dim: usize,
    rabitq_words: usize,
    score_ctx: &mut LeafScoreContext<'_>,
    candidates: &mut Vec<LeafCandidate>,
    live_mask_buf: &mut Vec<u64>,
    any_forwarded: &mut bool,
    target: usize,
    tracker: &mut KthTracker,
    allow_missing: bool,
    mut profile: Option<&mut AnnSearchProfile>,
) -> Result<bool> {
    let pool_high_water = target.saturating_mul(8).max(2048);
    for &fetch_pos in scan_order {
        let leaf_id = sorted_leaf_ids[fetch_pos];
        let opt_slice = &leaf_slices[fetch_pos];
        let Some(slice) = opt_slice.as_deref() else {
            if allow_missing {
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
        let prev_len = candidates.len();
        if !need_liveness_mask {
            let allowed_slots = if view.has_tombstones() {
                view.copy_live_mask_into(live_mask_buf);
                Some(live_mask_buf.as_slice())
            } else {
                None
            };
            let ex1_count = profile
                .as_deref_mut()
                .map(|p| &mut p.ex1_candidates_refined);
            score_leaf_view(&view, allowed_slots, score_ctx, candidates, ex1_count)?;
        } else {
            let (any_live, leaf_forwarded) =
                build_effective_mask(&view, seg_snap, dropped, live_mask_buf);
            if !any_live {
                continue;
            }
            *any_forwarded |= leaf_forwarded;
            let ex1_count = profile
                .as_deref_mut()
                .map(|p| &mut p.ex1_candidates_refined);
            score_leaf_view(&view, Some(live_mask_buf), score_ctx, candidates, ex1_count)?;
        }
        for cand in &candidates[prev_len..] {
            tracker.push(cand.dist);
        }
        // Maintain the leaf-level lower-bound prune threshold from the running pool.
        if let Some(kth) = tracker.kth() {
            score_ctx.prune_threshold = Some(kth);
            if candidates.len() > pool_high_water {
                candidates.retain(|c| c.lower_bound <= kth);
            }
        }
    }
    Ok(true)
}

/// Sort one leaf-id wave by `NodeId` for `MultiGet` and return the matching index order
/// for scanning in centroid-distance order.
fn prepare_leaf_wave(order: &[(usize, NodeId)]) -> (Vec<NodeId>, Vec<usize>) {
    let mut sorted: Vec<(NodeId, usize)> =
        order.iter().map(|&(rank, id)| (id, rank)).collect();
    sorted.sort_unstable_by_key(|&(id, _)| id);
    let sorted_ids: Vec<NodeId> = sorted.iter().map(|&(id, _)| id).collect();
    let mut scan_order: Vec<usize> = (0..sorted.len()).collect();
    scan_order.sort_unstable_by_key(|&idx| sorted[idx].1);
    (sorted_ids, scan_order)
}

/// Score the given leaves into `candidates`, preserving their closest-centroid-first order
/// during scanning while sorting leaf ids only for the RocksDB `MultiGet` lookup. Returns
/// `Ok(false)` without scoring further when a requested leaf blob is missing and
/// `allow_missing` is set (the stale-centroid-graph signal: the caller falls back to tree
/// traversal); otherwise a missing leaf is `CorruptedData`.
///
/// Batches with at least 32 unique leaves split into two centroid-distance waves:
/// Wave 1 (`(n / 3).clamp(16, 96)` leaves) is fetched and scanned while Wave 2's `MultiGet`
/// runs on a scoped I/O thread, overlapping storage latency with Wave 1 CPU scanning and
/// letting Wave 1's tightened `prune_threshold` accelerate Wave 2 scanning.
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
    tracker: &mut KthTracker,
    allow_missing: bool,
    mut profile: Option<&mut AnnSearchProfile>,
) -> Result<bool> {
    // Sort/dedupe ids for `multi_get_leaf_nodes_pinned`, retaining each unique leaf's
    // earliest position so scoring can follow centroid-distance order.
    let mut fetch_order: Vec<(NodeId, usize)> = leaf_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(distance_rank, id)| (id, distance_rank))
        .collect();
    fetch_order.sort_unstable_by_key(|&(id, distance_rank)| (id, distance_rank));
    fetch_order.dedup_by_key(|entry| entry.0);
    let sorted_leaf_ids: Vec<NodeId> = fetch_order.iter().map(|&(id, _)| id).collect();
    let unique_leaves = sorted_leaf_ids.len();
    if let Some(p) = profile.as_deref_mut() {
        p.leaves_probed += unique_leaves;
    }

    if unique_leaves < 32 {
        let io_start = profile.as_ref().map(|_| std::time::Instant::now());
        let leaf_slices = storage.multi_get_leaf_nodes_pinned(&sorted_leaf_ids)?;
        if let (Some(start), Some(p)) = (io_start, profile.as_deref_mut()) {
            p.leaf_io_ns += start.elapsed().as_nanos() as u64;
        }
        let mut scan_order: Vec<usize> = (0..unique_leaves).collect();
        scan_order.sort_unstable_by_key(|&pos| fetch_order[pos].1);
        let scan_start = profile.as_ref().map(|_| std::time::Instant::now());
        let ok = scan_leaf_wave(
            seg_snap,
            dropped,
            need_liveness_mask,
            &sorted_leaf_ids,
            &leaf_slices,
            &scan_order,
            dim,
            padded_dim,
            rabitq_words,
            score_ctx,
            candidates,
            live_mask_buf,
            any_forwarded,
            target,
            tracker,
            allow_missing,
            profile.as_deref_mut(),
        );
        if let (Some(start), Some(p)) = (scan_start, profile.as_deref_mut()) {
            p.leaf_scan_ns += start.elapsed().as_nanos() as u64;
        }
        return ok;
    }

    let mut ordered_unique: Vec<(usize, NodeId)> = fetch_order
        .iter()
        .map(|&(id, rank)| (rank, id))
        .collect();
    ordered_unique.sort_unstable_by_key(|&(rank, _)| rank);
    let w1_len = (unique_leaves / 3).clamp(16, 96).min(unique_leaves);
    let (w1_sorted, w1_scan_order) = prepare_leaf_wave(&ordered_unique[..w1_len]);
    let (w2_sorted, w2_scan_order) = prepare_leaf_wave(&ordered_unique[w1_len..]);

    let io_start = profile.as_ref().map(|_| std::time::Instant::now());
    let w1_slices = storage.multi_get_leaf_nodes_pinned(&w1_sorted)?;
    if let (Some(start), Some(p)) = (io_start, profile.as_deref_mut()) {
        p.leaf_io_ns += start.elapsed().as_nanos() as u64;
    }

    std::thread::scope(|scope| -> Result<bool> {
        let w2_handle = scope.spawn(|| storage.multi_get_leaf_nodes_pinned(&w2_sorted));

        let w1_scan_start = profile.as_ref().map(|_| std::time::Instant::now());
        let w1_result = scan_leaf_wave(
            seg_snap,
            dropped,
            need_liveness_mask,
            &w1_sorted,
            &w1_slices,
            &w1_scan_order,
            dim,
            padded_dim,
            rabitq_words,
            score_ctx,
            candidates,
            live_mask_buf,
            any_forwarded,
            target,
            tracker,
            allow_missing,
            profile.as_deref_mut(),
        );
        if let (Some(start), Some(p)) = (w1_scan_start, profile.as_deref_mut()) {
            p.leaf_scan_ns += start.elapsed().as_nanos() as u64;
        }

        let w1_ok = match w1_result {
            Ok(ok) => ok,
            Err(err) => {
                let _ = w2_handle.join();
                return Err(err);
            }
        };

        let join_start = profile.as_ref().map(|_| std::time::Instant::now());
        let w2_joined = w2_handle
            .join()
            .map_err(|_| TreeError::Storage("leaf fetch thread panicked".into()))?;
        if let (Some(start), Some(p)) = (join_start, profile.as_deref_mut()) {
            p.leaf_io_ns += start.elapsed().as_nanos() as u64;
        }
        let w2_slices = w2_joined?;
        if !w1_ok {
            return Ok(false);
        }

        let w2_scan_start = profile.as_ref().map(|_| std::time::Instant::now());
        let w2_result = scan_leaf_wave(
            seg_snap,
            dropped,
            need_liveness_mask,
            &w2_sorted,
            &w2_slices,
            &w2_scan_order,
            dim,
            padded_dim,
            rabitq_words,
            score_ctx,
            candidates,
            live_mask_buf,
            any_forwarded,
            target,
            tracker,
            allow_missing,
            profile.as_deref_mut(),
        );
        if let (Some(start), Some(p)) = (w2_scan_start, profile) {
            p.leaf_scan_ns += start.elapsed().as_nanos() as u64;
        }
        w2_result
    })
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

/// Heap item for bounded top-k `f16` centroid routing (largest distance on top).
#[derive(Clone, Copy)]
struct FlatRouteHeapItem {
    dist: f32,
    parent_dense: u32,
    child_idx: u32,
}

impl PartialEq for FlatRouteHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for FlatRouteHeapItem {}

impl PartialOrd for FlatRouteHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FlatRouteHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.parent_dense.cmp(&other.parent_dense))
            .then_with(|| self.child_idx.cmp(&other.child_idx))
    }
}

#[inline]
fn cmp_flat_route_winner(a: &(NodeId, f32, u32), b: &(NodeId, f32, u32)) -> Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

/// Fast flat-arena tree traversal scoring children from in-memory `f16` centroids, keeping a
/// bounded top-`keep_f16` heap per level and exact-rescoring only those winners in `f32`.
///
/// Returns `Ok(None)` when the arena cannot serve the traversal (a frontier child is missing
/// from the dense index) so the caller falls back to the general RaBitQ/hash-cache path.
#[allow(clippy::too_many_arguments)]
fn traverse_flat_f16(
    flat: &FlatCentroidTree,
    meta: &AnnMeta,
    q: &[f32],
    metric: DistanceMetric,
    nprobe: usize,
    internal_beam: usize,
    dim: usize,
    root_dense: usize,
) -> Result<Option<Vec<(NodeId, f32)>>> {
    let mut frontier_dense: Vec<usize> = Vec::with_capacity(internal_beam.max(1));
    frontier_dense.push(root_dense);
    let mut next_dense: Vec<usize> = Vec::new();
    let mut dists: Vec<f32> = Vec::new();
    let mut winners: Vec<(NodeId, f32, u32)> = Vec::new();
    let mut heap: BinaryHeap<FlatRouteHeapItem> = BinaryHeap::new();
    let mut level = meta.root_level;

    while level > 0 {
        let level_keep = if level == 1 { nprobe } else { internal_beam };
        let keep_f16 = level_keep + (level_keep / 8).clamp(16, 64);
        heap.clear();
        for &parent_dense in &frontier_dense {
            let view = flat.get_dense(parent_dense);
            let child_count = view.child_count();
            if child_count == 0 {
                continue;
            }
            search_distances_batch_f16(
                metric,
                q,
                view.child_centroids_f16(),
                dim,
                &mut dists,
            );
            debug_assert_eq!(dists.len(), child_count);
            for (child_idx, &d) in dists.iter().enumerate() {
                let item = FlatRouteHeapItem {
                    dist: d,
                    parent_dense: parent_dense as u32,
                    child_idx: child_idx as u32,
                };
                if heap.len() < keep_f16 {
                    heap.push(item);
                } else if let Some(mut top) = heap.peek_mut()
                    && item < *top
                {
                    *top = item;
                }
            }
        }
        winners.clear();
        winners.reserve(heap.len());
        for item in heap.drain() {
            let view = flat.get_dense(item.parent_dense as usize);
            let child_idx = item.child_idx as usize;
            let exact = search_distance(metric, q, view.child_centroid(child_idx, dim));
            let node_id = view.child_ids()[child_idx];
            let dense_idx = view.child_dense_indices()[child_idx];
            winners.push((node_id, exact, dense_idx));
        }
        select_top_k(&mut winners, level_keep, cmp_flat_route_winner);
        if winners.is_empty() {
            return Err(TreeError::CorruptedData(format!(
                "internal frontier empty during search at level {level}"
            )));
        }
        if level == 1 {
            return Ok(Some(
                winners.into_iter().map(|(id, d, _)| (id, d)).collect(),
            ));
        }
        if winners.iter().any(|w| w.2 == u32::MAX) {
            return Ok(None);
        }
        next_dense.clear();
        next_dense.extend(winners.iter().map(|w| w.2 as usize));
        std::mem::swap(&mut frontier_dense, &mut next_dense);
        level -= 1;
    }
    Ok(Some(Vec::new()))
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
    if let Some(flat) = flat_tree
        && flat.f16_usable
        && let Some(root_dense) = flat.root_dense_idx(meta.root_id)
        && let Some(leaves) = traverse_flat_f16(
            flat,
            meta,
            q,
            config.metric,
            nprobe,
            internal_beam,
            dim,
            root_dense,
        )?
    {
        return Ok(leaves);
    }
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
