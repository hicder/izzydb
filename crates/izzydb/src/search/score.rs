//! Leaf scoring, candidate finalization, and top-k selection.

use crate::simd::{self, LeafCandidate};
use izzydb_core::config::{DistanceMetric, NodeId, RowId, TreeConfig};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::{dot_product, l2_squared, search_distance_bytes};
use izzydb_rabitq::{
    Quantized4BitQuery, QuantizedQueryMeta, QueryScratch, RabitqQuantizer, pack_4bit_query,
    pack_query_bits_from_diff_bytes_into, pack_query_bits_into,
};
use izzydb_storage::node::{LeafNodeView, PackedInternalNode};
use izzydb_storage::{DBPinnableSlice, Storage};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const ROUTING_SLOT_CAP: usize = 1024;

const fn make_routing_slot_bytes() -> [u8; ROUTING_SLOT_CAP * 8] {
    let mut arr = [0u8; ROUTING_SLOT_CAP * 8];
    let mut i = 0;
    while i < ROUTING_SLOT_CAP {
        let le = (i as u64).to_le_bytes();
        let mut b = 0;
        while b < 8 {
            arr[i * 8 + b] = le[b];
            b += 1;
        }
        i += 1;
    }
    arr
}

static ROUTING_SLOT_BYTES: [u8; ROUTING_SLOT_CAP * 8] = make_routing_slot_bytes();

#[inline]
fn routing_slot_id_bytes(padded_n: usize) -> &'static [u8] {
    &ROUTING_SLOT_BYTES[..padded_n * 8]
}

/// Precomputed query state for scoring `PackedInternalNode` RaBitQ child codes.
///
/// Quantizes `P^{-1}(q - routing_ref)` once per query so every internal-node expansion reuses
/// the same 4 bit-planes across all levels for `L2Squared` and `Cosine` routing.
///
/// ```text
/// if let Some(rq) = RoutingQuery::prepare(storage, quantizer, &q, metric, meta.root_level) {
///     rq.score_node(node, &mut approx);
/// }
/// ```
pub(crate) struct RoutingQuery {
    /// Four quantized bit-planes for `P^{-1}(q - routing_ref)`.
    planes: [Vec<u64>; 4],
    /// Quantization scale/offset metadata for `planes`.
    q_meta: QuantizedQueryMeta,
    /// Squared residual norm `||q - routing_ref||^2`.
    q_res_norm_sq: f32,
    /// Exact search distance when a child centroid equals `routing_ref`.
    zero_res_dist: f32,
    /// `1 / sqrt(padded_dim)`.
    inv_sqrt_padded_dim: f32,
    /// Number of 64-bit RaBitQ words per vector.
    rabitq_words: usize,
    /// Distance metric (`L2Squared` or `Cosine`).
    metric: DistanceMetric,
}

/// Compute rotated query residual `rot_q_res`, `||q - routing_ref||^2`, and `zero_res_dist`
/// for global-mean RaBitQ queries. Returns `None` if `metric != DotProduct` and no valid
/// `routing_ref` is initialized on `storage`.
#[inline]
fn prepare_global_query_residual(
    storage: &Storage,
    quantizer: &RabitqQuantizer,
    q: &[f32],
    metric: DistanceMetric,
    rot_q_res: &mut Vec<f32>,
) -> Option<(f32, f32)> {
    rot_q_res.reserve(quantizer.padded_dim());
    if metric == DistanceMetric::DotProduct {
        quantizer.rotate_into(q, rot_q_res);
        return Some((0.0, 0.0));
    }
    let routing_ref = storage.routing_ref()?;
    if routing_ref.len() != q.len() {
        return None;
    }
    let mut q_res = Vec::with_capacity(q.len());
    for (&qv, &rv) in q.iter().zip(routing_ref.iter()) {
        q_res.push(qv - rv);
    }
    let d2 = l2_squared(q, &routing_ref);
    let zero = match metric {
        DistanceMetric::L2Squared => d2,
        DistanceMetric::Cosine => (1.0 - dot_product(q, &routing_ref)).max(0.0),
        DistanceMetric::DotProduct => unreachable!(),
    };
    quantizer.rotate_into(&q_res, rot_q_res);
    Some((d2, zero))
}

impl RoutingQuery {
    /// Prepare a global-mean RaBitQ routing query if `metric` uses RaBitQ routing and a
    /// global `routing_ref` is initialized on `storage`.
    pub(crate) fn prepare(
        storage: &Storage,
        quantizer: &RabitqQuantizer,
        q: &[f32],
        metric: DistanceMetric,
        root_level: u8,
    ) -> Option<Self> {
        if root_level == 0 || metric == DistanceMetric::DotProduct {
            return None;
        }
        let mut rot_q_res = Vec::with_capacity(quantizer.padded_dim());
        let (q_res_norm_sq, zero_res_dist) =
            prepare_global_query_residual(storage, quantizer, q, metric, &mut rot_q_res)?;
        let rabitq_words = quantizer.num_words();
        let mut planes = std::array::from_fn(|_| vec![0u64; rabitq_words]);
        let q_meta = pack_query_bits_into(&rot_q_res, &mut planes);
        Some(Self {
            planes,
            q_meta,
            q_res_norm_sq,
            zero_res_dist,
            inv_sqrt_padded_dim: quantizer.inv_sqrt_padded_dim(),
            rabitq_words,
            metric,
        })
    }

    /// Score every child of `node` via its 8-wide RaBitQ codes, populating `out` with
    /// `(doc_id = child_idx as u64, dist = estimated_dist)`. Returns `false` if `node` lacks
    /// RaBitQ codes or exceeds the static slot-index buffer.
    #[inline]
    pub(crate) fn score_node(
        &self,
        node: &PackedInternalNode,
        out: &mut Vec<LeafCandidate>,
    ) -> bool {
        let n = node.child_ids.len();
        if !node.has_rabitq_codes() || n == 0 {
            return false;
        }
        let padded_n = n.next_multiple_of(8);
        if padded_n > ROUTING_SLOT_CAP {
            return false;
        }
        let slot_bytes = routing_slot_id_bytes(padded_n);
        let codes_bytes = node.child_codes_bytes();
        let pop_bytes = node.child_code_popcounts_bytes();
        let res_bytes = node.child_res_norm_sqs_bytes();
        let scales_bytes = node.child_scales_bytes();
        out.clear();
        simd::score_leaf_rabitq(
            &simd::RabitqLeafScoreParams {
                slot_cap: n,
                rabitq_words: self.rabitq_words,
                popcount_u32: true,
                doc_ids_bytes: slot_bytes,
                codes_bytes: &codes_bytes,
                code_popcounts_bytes: &pop_bytes,
                res_norm_sqs_bytes: &res_bytes,
                scales_bytes: &scales_bytes,
                q0: &self.planes[0],
                q1: &self.planes[1],
                q2: &self.planes[2],
                q3: &self.planes[3],
                vl: self.q_meta.vl,
                delta: self.q_meta.delta,
                sum_q: self.q_meta.sum_q,
                inv_sqrt_padded_dim: self.inv_sqrt_padded_dim,
                q_res_norm_sq: self.q_res_norm_sq,
                zero_res_dist: self.zero_res_dist,
                metric: self.metric,
            },
            out,
        );
        true
    }
}

/// Precomputed query state for brute-force scanning sealed 4-bit rotated `cf_rabitq_codes` slabs.
///
/// Quantizes `P^{-1}(q - routing_ref)` once per query into symmetric `i8` even/odd lanes and
/// scores 64-row batches from flat segment slabs via AVX-512 VNNI with software prefetching.
///
/// ```text
/// if let Some(scan_q) = RabitqScanQuery::prepare(storage, quantizer, &q, config.metric) {
///     scan_q.score_batch(slab, &locals, &mut dists);
/// }
/// ```
pub(crate) struct RabitqScanQuery {
    /// Symmetric `i8` quantized rotated query split into even/odd coordinate arrays.
    q4: Quantized4BitQuery,
    /// Squared residual norm `||q - routing_ref||^2` (`0.0` for `DotProduct`).
    q_res_norm_sq: f32,
    /// Distance returned when a stored vector equals the reference centroid.
    zero_res_dist: f32,
    /// Number of 64-bit RaBitQ words (`padded_dim / 64`).
    rabitq_words: usize,
    /// Distance metric (`L2Squared`, `Cosine`, or `DotProduct`).
    metric: DistanceMetric,
}

impl RabitqScanQuery {
    /// Prepare a 4-bit asymmetric scan query against `storage`'s global `routing_ref` (or zero for `DotProduct`).
    pub(crate) fn prepare(
        storage: &Storage,
        quantizer: &RabitqQuantizer,
        q: &[f32],
        metric: DistanceMetric,
    ) -> Option<Self> {
        let mut rot_q_res = Vec::with_capacity(quantizer.padded_dim());
        let (q_res_norm_sq, zero_res_dist) =
            prepare_global_query_residual(storage, quantizer, q, metric, &mut rot_q_res)?;
        let q4 = pack_4bit_query(&rot_q_res);
        Some(Self {
            q4,
            q_res_norm_sq,
            zero_res_dist,
            rabitq_words: quantizer.num_words(),
            metric,
        })
    }

    #[inline]
    pub(crate) fn rabitq_words(&self) -> usize {
        self.rabitq_words
    }

    /// Score a batch of `locals` inside a contiguous segment slab `slab` into `out_dists`.
    #[inline]
    pub(crate) fn score_batch(&self, slab: &[u8], locals: &[u32], out_dists: &mut [f32]) {
        let stride = izzydb_storage::rabitq_slot_stride(self.rabitq_words);
        simd::score_packed_4bit_batch(
            slab,
            locals,
            stride,
            &self.q4.q_even,
            &self.q4.q_odd,
            self.q4.delta_q,
            self.q4.sum_rot_q,
            self.q_res_norm_sq,
            self.zero_res_dist,
            self.metric,
            out_dists,
        );
    }

    /// Score a single chunk slot record (used on rare segment cache eviction fallback).
    #[inline]
    pub(crate) fn score_slot_bytes(&self, slot_bytes: &[u8]) -> f32 {
        match self.metric {
            DistanceMetric::L2Squared => simd::score_packed_4bit_slot::<{ simd::METRIC_L2 }>(
                slot_bytes,
                &self.q4.q_even,
                &self.q4.q_odd,
                self.q4.delta_q,
                self.q4.sum_rot_q,
                self.q_res_norm_sq,
                self.zero_res_dist,
            ),
            DistanceMetric::Cosine => simd::score_packed_4bit_slot::<{ simd::METRIC_COSINE }>(
                slot_bytes,
                &self.q4.q_even,
                &self.q4.q_odd,
                self.q4.delta_q,
                self.q4.sum_rot_q,
                self.q_res_norm_sq,
                self.zero_res_dist,
            ),
            DistanceMetric::DotProduct => simd::score_packed_4bit_slot::<{ simd::METRIC_DOT }>(
                slot_bytes,
                &self.q4.q_even,
                &self.q4.q_odd,
                self.q4.delta_q,
                self.q4.sum_rot_q,
                self.q_res_norm_sq,
                self.zero_res_dist,
            ),
        }
    }
}

#[allow(dead_code)]
pub(crate) fn parse_leaf_views<'a>(
    leaf_ids: &[NodeId],
    leaf_slices: &'a [Option<DBPinnableSlice<'a>>],
    config: &TreeConfig,
    quantizer: &RabitqQuantizer,
) -> Result<Vec<Option<LeafNodeView<'a>>>> {
    let dim = config.dim;
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let mut views = Vec::with_capacity(leaf_ids.len());
    for (&leaf_id, opt_slice) in leaf_ids.iter().zip(leaf_slices.iter()) {
        let slice = opt_slice.as_ref().ok_or_else(|| {
            TreeError::CorruptedData(format!("missing leaf blob for leaf {leaf_id}"))
        })?;
        views.push(Some(LeafNodeView::parse(
            slice,
            dim,
            padded_dim,
            rabitq_words,
        )?));
    }
    Ok(views)
}

pub(crate) struct LeafScoreContext<'a> {
    pub q: &'a [f32],
    pub scratch: &'a mut QueryScratch,
    pub dot_q_meta: Option<QuantizedQueryMeta>,
    pub inv_sqrt_padded_dim: f32,
    pub rabitq_words: usize,
    pub metric: DistanceMetric,
}

pub(crate) fn score_leaf_view(
    view: &LeafNodeView<'_>,
    allowed_slots: Option<&[u64]>,
    ctx: &mut LeafScoreContext<'_>,
    candidates: &mut Vec<LeafCandidate>,
) {
    let (q_res_norm_sq, zero_res_dist, q_meta) = match ctx.metric {
        DistanceMetric::L2Squared => {
            let d2 = simd::l2_squared_bytes(ctx.q, view.centroid_bytes);
            let meta = pack_query_bits_from_diff_bytes_into(
                &ctx.scratch.rot_q,
                view.rotated_centroid_bytes,
                &mut ctx.scratch.rot_diff,
                &mut ctx.scratch.planes,
            );
            (d2, d2, meta)
        }
        DistanceMetric::Cosine => {
            let d2 = simd::l2_squared_bytes(ctx.q, view.centroid_bytes);
            let zero = (1.0 - simd::dot_product_bytes(ctx.q, view.centroid_bytes)).max(0.0);
            let meta = pack_query_bits_from_diff_bytes_into(
                &ctx.scratch.rot_q,
                view.rotated_centroid_bytes,
                &mut ctx.scratch.rot_diff,
                &mut ctx.scratch.planes,
            );
            (d2, zero, meta)
        }
        DistanceMetric::DotProduct => {
            let zero = -simd::dot_product_bytes(ctx.q, view.centroid_bytes);
            (0.0, zero, ctx.dot_q_meta.unwrap())
        }
    };

    simd::score_leaf_rabitq_masked(
        &simd::RabitqLeafScoreParams {
            slot_cap: view.slot_cap,
            rabitq_words: ctx.rabitq_words,
            popcount_u32: view.popcount_u32,
            doc_ids_bytes: view.row_ids_bytes,
            codes_bytes: view.codes_bytes,
            code_popcounts_bytes: view.code_popcounts_bytes,
            res_norm_sqs_bytes: view.res_norm_sqs_bytes,
            scales_bytes: view.scales_bytes,
            q0: &ctx.scratch.planes[0],
            q1: &ctx.scratch.planes[1],
            q2: &ctx.scratch.planes[2],
            q3: &ctx.scratch.planes[3],
            vl: q_meta.vl,
            delta: q_meta.delta,
            sum_q: q_meta.sum_q,
            inv_sqrt_padded_dim: ctx.inv_sqrt_padded_dim,
            q_res_norm_sq,
            zero_res_dist,
            metric: ctx.metric,
        },
        allowed_slots,
        candidates,
    );
}

pub(crate) fn score_exact_vectors(
    storage: &Storage,
    q: &[f32],
    sorted_rows: &[RowId],
    k: usize,
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    let mut exact = score_exact_chunk(storage, q, sorted_rows, dim, metric)?;
    select_top_k(&mut exact, k, cmp_dist_row);
    Ok(exact)
}

/// Parallel exact rerank for scattered shortlist `sorted_rows` spanning many cold `cf_vector_chunks`.
pub(crate) fn score_exact_vectors_scattered(
    storage: &Storage,
    q: &[f32],
    sorted_rows: &[RowId],
    k: usize,
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    if sorted_rows.len() < 48 {
        return score_exact_vectors(storage, q, sorted_rows, k, dim, metric);
    }
    let chunk_size = sorted_rows.len().div_ceil(8).max(16);
    let parts: Vec<Vec<(RowId, f32)>> = sorted_rows
        .par_chunks(chunk_size)
        .map(|chunk| score_exact_chunk(storage, q, chunk, dim, metric))
        .collect::<Result<Vec<_>>>()?;
    let mut exact: Vec<(RowId, f32)> = parts.into_iter().flatten().collect();
    select_top_k(&mut exact, k, cmp_dist_row);
    Ok(exact)
}

fn score_exact_chunk(
    storage: &Storage,
    q: &[f32],
    sorted_rows: &[RowId],
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    let expected_bytes = dim * 4;
    let mut exact = Vec::with_capacity(sorted_rows.len());
    storage.visit_vectors_pinned(sorted_rows, |idx, opt_slice| {
        let row_id = sorted_rows[idx];
        let slice = opt_slice.ok_or_else(|| {
            TreeError::CorruptedData(format!("missing vector {row_id:?} in vector storage"))
        })?;
        if slice.len() != expected_bytes {
            return Err(TreeError::CorruptedData(format!(
                "vector {row_id:?} expected {expected_bytes} bytes, got {}",
                slice.len()
            )));
        }
        exact.push((row_id, search_distance_bytes(metric, q, slice)));
        Ok(())
    })?;
    Ok(exact)
}

pub(crate) fn finalize_candidates(
    storage: &Storage,
    q: &[f32],
    mut candidates: Vec<LeafCandidate>,
    k: usize,
    rerank_candidates: Option<usize>,
    dim: usize,
    metric: DistanceMetric,
) -> Result<Vec<(RowId, f32)>> {
    let Some(rerank_k) = rerank_candidates else {
        select_top_k(&mut candidates, k, cmp_cand_dist_id);
        return Ok(candidates
            .into_iter()
            .map(|c| (RowId(c.doc_id), c.dist))
            .collect());
    };

    let shortlist_len = rerank_k.max(k);
    select_top_k(&mut candidates, shortlist_len, cmp_cand_dist_id);
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    candidates.sort_unstable_by_key(|c| c.doc_id);
    let sorted_rows: Vec<RowId> = candidates.iter().map(|c| RowId(c.doc_id)).collect();
    score_exact_vectors(storage, q, &sorted_rows, k, dim, metric)
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapEntry {
    pub dist: f32,
    pub node_id: NodeId,
    pub level: u8,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior on BinaryHeap.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn make_min_heap() -> BinaryHeap<HeapEntry> {
    BinaryHeap::new()
}

/// Ordered key for a queued leaf centroid.
#[derive(Debug, Clone, Copy)]
struct LeafKey {
    dist: f32,
    node_id: NodeId,
}

impl PartialEq for LeafKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for LeafKey {}

impl Ord for LeafKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node_id.cmp(&other.node_id))
    }
}

impl PartialOrd for LeafKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Bounded leaf frontier that keeps only the `cap` nearest leaf centroids in a flat
/// cache-local min-max heap (`Vec<LeafKey>`).
///
/// Unlike the shared traversal heap, leaves never compete with internal nodes, and hopeless
/// leaves are rejected in an `O(1)` comparison on cache line `0` or replace the maximum
/// without `BTreeSet` node allocations. Both `best_dist()` and `pop_best()` preserve the
/// exact `(dist, node_id)` ordering of a bounded ordered set.
///
/// ```text
/// let mut q = BoundedLeafQueue::new(64);
/// q.push(HeapEntry { dist: 1.5, node_id: 9, level: 0 });
/// assert_eq!(q.best_dist(), Some(1.5));
/// ```
pub(crate) struct BoundedLeafQueue {
    /// Min-max heap of up to `cap` queued leaves ordered by `(dist, node_id)`.
    heap: Vec<LeafKey>,
    /// Maximum number of retained leaves.
    cap: usize,
}

impl BoundedLeafQueue {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            heap: Vec::with_capacity(cap.min(256)),
            cap,
        }
    }

    pub(crate) fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
        while self.heap.len() > cap {
            self.pop_max();
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Distance of the nearest queued leaf, if any.
    #[inline]
    pub(crate) fn best_dist(&self) -> Option<f32> {
        self.heap.first().map(|entry| entry.dist)
    }

    #[inline]
    fn is_min_level(idx: usize) -> bool {
        ((idx + 1).ilog2() & 1) == 0
    }

    #[inline]
    fn max_idx(&self) -> usize {
        let len = self.heap.len();
        if len <= 1 {
            0
        } else if len == 2 || self.heap[1] >= self.heap[2] {
            1
        } else {
            2
        }
    }

    #[inline]
    fn bubble_up_dir<const MIN: bool>(&mut self, mut i: usize) {
        while i >= 3 {
            let gp = (((i - 1) >> 1) - 1) >> 1;
            let swap = if MIN {
                self.heap[i] < self.heap[gp]
            } else {
                self.heap[i] > self.heap[gp]
            };
            if swap {
                self.heap.swap(i, gp);
                i = gp;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn bubble_up(&mut self, idx: usize) {
        if idx == 0 {
            return;
        }
        let p = (idx - 1) >> 1;
        if Self::is_min_level(idx) {
            if self.heap[idx] > self.heap[p] {
                self.heap.swap(idx, p);
                self.bubble_up_dir::<false>(p);
            } else {
                self.bubble_up_dir::<true>(idx);
            }
        } else if self.heap[idx] < self.heap[p] {
            self.heap.swap(idx, p);
            self.bubble_up_dir::<true>(p);
        } else {
            self.bubble_up_dir::<false>(idx);
        }
    }

    #[inline]
    fn trickle_down<const MIN: bool>(&mut self, mut i: usize) {
        let len = self.heap.len();
        loop {
            let c1 = 2 * i + 1;
            if c1 >= len {
                break;
            }
            let c2 = c1 + 1;
            let mut best = c1;
            let mut is_grand = false;
            let mut best_key = self.heap[c1];

            if c2 < len {
                let k = self.heap[c2];
                if (MIN && k < best_key) || (!MIN && k > best_key) {
                    best = c2;
                    best_key = k;
                }
            }
            let gc_start = 2 * c1 + 1;
            let gc_end = (gc_start + 4).min(len);
            for gc in gc_start..gc_end {
                let k = self.heap[gc];
                if (MIN && k < best_key) || (!MIN && k > best_key) {
                    best = gc;
                    best_key = k;
                    is_grand = true;
                }
            }

            let better = if MIN {
                best_key < self.heap[i]
            } else {
                best_key > self.heap[i]
            };
            if is_grand {
                if better {
                    self.heap.swap(i, best);
                    let p = (best - 1) >> 1;
                    let fix_parent = if MIN {
                        self.heap[best] > self.heap[p]
                    } else {
                        self.heap[best] < self.heap[p]
                    };
                    if fix_parent {
                        self.heap.swap(best, p);
                    }
                    i = best;
                    continue;
                }
            } else if better {
                self.heap.swap(i, best);
            }
            break;
        }
    }

    fn pop_max(&mut self) {
        if self.heap.is_empty() {
            return;
        }
        let m = self.max_idx();
        self.heap.swap_remove(m);
        if m < self.heap.len() {
            if Self::is_min_level(m) {
                self.trickle_down::<true>(m);
            } else {
                self.trickle_down::<false>(m);
            }
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, entry: HeapEntry) {
        if self.cap == 0 {
            return;
        }
        let key = LeafKey {
            dist: entry.dist,
            node_id: entry.node_id,
        };
        if self.heap.len() < self.cap {
            let idx = self.heap.len();
            self.heap.push(key);
            self.bubble_up(idx);
            return;
        }
        let m = self.max_idx();
        if key < self.heap[m] {
            if m == 0 {
                self.heap[0] = key;
                return;
            }
            if key < self.heap[0] {
                self.heap[m] = self.heap[0];
                self.heap[0] = key;
            } else {
                self.heap[m] = key;
            }
            self.trickle_down::<false>(m);
        }
    }

    #[inline]
    pub(crate) fn pop_best(&mut self) -> Option<NodeId> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap.swap_remove(0);
        if !self.heap.is_empty() {
            self.trickle_down::<true>(0);
        }
        Some(top.node_id)
    }
}

#[inline]
pub(crate) fn select_top_k<T, F>(items: &mut Vec<T>, limit: usize, cmp: F)
where
    F: Fn(&T, &T) -> Ordering,
{
    if limit == 0 {
        items.clear();
        return;
    }
    if items.len() > limit {
        items.select_nth_unstable_by(limit - 1, &cmp);
        items.truncate(limit);
    }
    items.sort_unstable_by(cmp);
}

#[inline]
pub(super) fn cmp_dist_row(a: &(RowId, f32), b: &(RowId, f32)) -> Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
pub(super) fn cmp_node_dist_id(a: &(NodeId, f32), b: &(NodeId, f32)) -> Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
pub(super) fn cmp_cand_dist_id(a: &LeafCandidate, b: &LeafCandidate) -> Ordering {
    a.dist
        .total_cmp(&b.dist)
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn bounded_leaf_queue_matches_btreeset_model() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for cap in [0usize, 1, 2, 3, 5, 16, 128] {
            let mut q = BoundedLeafQueue::new(cap);
            let mut model: BTreeSet<LeafKey> = BTreeSet::new();
            let mut cur_cap = cap;
            for step in 0..2000 {
                let op = next_u64() % 10;
                if op < 6 {
                    let dist = ((next_u64() % 200) as f32) * 0.25;
                    let node_id = (next_u64() % 500) as NodeId;
                    q.push(HeapEntry {
                        dist,
                        node_id,
                        level: 0,
                    });
                    if cur_cap > 0 {
                        model.insert(LeafKey { dist, node_id });
                        while model.len() > cur_cap {
                            model.pop_last();
                        }
                    }
                } else if op < 9 {
                    assert_eq!(q.best_dist(), model.first().map(|e| e.dist));
                    assert_eq!(q.pop_best(), model.pop_first().map(|e| e.node_id));
                } else if step % 37 == 0 && cur_cap > 0 {
                    cur_cap = cur_cap.saturating_sub(1);
                    q.set_cap(cur_cap);
                    while model.len() > cur_cap {
                        model.pop_last();
                    }
                }
                assert_eq!(q.is_empty(), model.is_empty());
                assert_eq!(q.best_dist(), model.first().map(|e| e.dist));
            }
            while !model.is_empty() {
                assert_eq!(q.pop_best(), model.pop_first().map(|e| e.node_id));
            }
            assert_eq!(q.pop_best(), None);
        }
    }
}
