//! Optional in-memory navigable proximity graph over leaf centroids (`CentroidGraph`).
//!
//! Compact form: centroids are stored as `f16` bits and adjacency as a flat
//! fixed-stride array (`neighbors[i * degree + j]`, `u32::MAX` padding), which is
//! also the persisted sidecar encoding (see [`CentroidGraph::encode`]). At 1.43M
//! leaves / dim 96 / degree 32 this is ~183 MiB adjacency + ~275 MiB centroids.
//! Query routing runs a greedy beam search (`ef`) that visits a few hundred
//! centroids instead of expanding tens of thousands of tree children. The
//! hierarchical tree remains the source of truth; the graph is an optional routing
//! accelerator, is invalidated atomically on tree-structurally-changing commits,
//! and falls back to tree traversal when absent/stale.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use izzydb_core::config::{DistanceMetric, NodeId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::search_distance;

/// Sentinel in the flat adjacency array marking unused neighbor slots.
const NO_NEIGHBOR: u32 = u32::MAX;

/// Convert an `f32` to IEEE-754 binary16 bits (round-to-nearest-even; finite
/// overflow saturates to the largest finite binary16, matching centroid ranges).
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp_raw == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp_raw - 112; // binary16 biased exponent for normal results
    if e >= 31 {
        return sign | 0x7BFF;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal: include the implicit leading bit and shift into place.
        let m = mant | 0x800000;
        let shift = (126 - exp_raw) as u32;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        return sign | (((m + half - 1 + lsb) >> shift) as u16);
    }
    let rounded = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
    sign | ((e as u16) << 10) | (rounded as u16)
}

/// Convert IEEE-754 binary16 bits back to `f32` (exact for all finite values).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize the mantissa.
        let mut e: i32 = 1;
        let mut m = mant;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        return f32::from_bits(sign | (((e + 112) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Heap item ordered by ascending distance (for min-heap candidate frontiers).
#[derive(PartialEq)]
struct DistItem {
    dist: f32,
    idx: u32,
}

impl Eq for DistItem {}

impl PartialOrd for DistItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DistItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse: BinaryHeap pops the smallest distance first.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Max-heap item for the bounded result pool (largest distance on top).
#[derive(PartialEq)]
struct PoolItem {
    dist: f32,
    idx: u32,
}

impl Eq for PoolItem {}

impl PartialOrd for PoolItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PoolItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// In-memory single-layer navigable proximity graph over leaf centroids.
///
/// Built by greedy beam insertion (HNSW/Vamana style): each leaf is linked to its
/// `degree` nearest graph neighbours with bidirectional edges pruned to `degree`.
/// Persisted via [`CentroidGraph::encode`] as a compact sidecar (f16 centroids +
/// flat fixed-stride adjacency) and loaded on open when present.
///
/// ```text
/// let graph = CentroidGraph::build(&leaf_ids, &flat_centroids, dim, metric, 32, 128);
/// let hits: Vec<(NodeId, f32)> = graph.search(&query, 100, 256, metric);
/// assert_eq!(hits.len(), 100);
/// ```
#[derive(Debug, Clone)]
pub struct CentroidGraph {
    /// Vector dimensionality of stored centroids.
    pub dim: usize,
    /// Distance metric the graph was built for.
    pub metric: DistanceMetric,
    /// Maximum out-degree (`R`) per node (flat adjacency stride).
    pub degree: usize,
    /// Leaf node ids in graph index order.
    pub node_ids: Vec<NodeId>,
    /// Contiguous flat `[num_leaves * dim]` leaf centroids as binary16 bits.
    pub centroids_f16: Vec<u16>,
    /// Flat fixed-stride adjacency `[num_leaves * degree]` (graph indices,
    /// `u32::MAX`-padded at the tail of each row).
    pub neighbors: Vec<u32>,
}

impl CentroidGraph {
    /// Build the graph by greedy beam insertion over `leaf_ids`/`flat_centroids`.
    ///
    /// Each node's out-edges are truncated to its `degree` nearest neighbours found
    /// by the build beam search (the beam may return up to `ef_build` candidates).
    pub fn build(
        leaf_ids: &[NodeId],
        flat_centroids: &[f32],
        dim: usize,
        metric: DistanceMetric,
        degree: usize,
        ef_build: usize,
    ) -> Self {
        debug_assert_eq!(flat_centroids.len(), leaf_ids.len() * dim);
        let degree = degree.max(1);
        let n = leaf_ids.len();
        let mut adj: Vec<Vec<u32>> = Vec::with_capacity(n);
        for i in 0..n {
            adj.push(Vec::new());
            if i == 0 {
                continue;
            }
            let ef = ef_build.max(degree).max(1);
            let query = &flat_centroids[i * dim..(i + 1) * dim];
            let found = beam_search_prefix(flat_centroids, &adj, dim, metric, query, ef, i);
            // `found` is distance-sorted; keep only the `degree` nearest.
            let mut nbrs: Vec<u32> = Vec::with_capacity(degree.min(found.len()));
            for &(idx, _) in found.iter().take(degree) {
                if !nbrs.contains(&idx) {
                    nbrs.push(idx);
                }
            }
            adj[i] = nbrs;
            for k in 0..adj[i].len() {
                let nb = adj[i][k] as usize;
                add_bidirectional(
                    &mut adj,
                    flat_centroids,
                    dim,
                    metric,
                    degree,
                    nb,
                    i,
                );
            }
        }
        let mut centroids_f16 = Vec::with_capacity(flat_centroids.len());
        for &v in flat_centroids {
            centroids_f16.push(f32_to_f16_bits(v));
        }
        let mut neighbors = vec![NO_NEIGHBOR; n * degree];
        for (i, row) in adj.iter().enumerate() {
            for (j, &nb) in row.iter().enumerate() {
                neighbors[i * degree + j] = nb;
            }
        }
        Self {
            dim,
            metric,
            degree,
            node_ids: leaf_ids.to_vec(),
            centroids_f16,
            neighbors,
        }
    }

    /// Neighbour graph indices of node `idx` (sentinel padding excluded).
    pub fn neighbors_of(&self, idx: usize) -> &[u32] {
        let start = idx * self.degree;
        let row = &self.neighbors[start..start + self.degree];
        let end = row.iter().position(|&v| v == NO_NEIGHBOR).unwrap_or(row.len());
        &row[..end]
    }

    /// Expand the `f16` centroid of graph node `idx` into `out` (`out.len() == dim`).
    pub fn centroid_f32(&self, idx: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.dim);
        let start = idx * self.dim;
        for (dst, &bits) in out.iter_mut().zip(&self.centroids_f16[start..start + self.dim]) {
            *dst = f16_bits_to_f32(bits);
        }
    }

    fn dist_to(&self, idx: u32, query: &[f32], metric: DistanceMetric, scratch: &mut [f32]) -> f32 {
        self.centroid_f32(idx as usize, scratch);
        search_distance(metric, query, scratch)
    }

    /// Number of graph nodes (leaves).
    pub fn len(&self) -> usize {
        self.node_ids.len()
    }

    /// Whether the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.node_ids.is_empty()
    }

    /// Greedy beam search for the `count` nearest leaf centroids to `query`.
    ///
    /// `ef` is the beam width (candidate pool size); callers typically pass
    /// `ef = max(count * 3 / 2, 128)`. Distances are scored from the stored `f16`
    /// centroids (exact expansion per visited node), which is ample for routing.
    pub fn search(
        &self,
        query: &[f32],
        count: usize,
        ef: usize,
        metric: DistanceMetric,
    ) -> Vec<(NodeId, f32)> {
        if self.node_ids.is_empty() || count == 0 {
            return Vec::new();
        }
        let ef = ef.max(count).max(1);
        let mut scratch = vec![0.0f32; self.dim];
        let mut visited: HashSet<u32> = HashSet::new();
        let mut frontier: BinaryHeap<DistItem> = BinaryHeap::new();
        let mut pool: BinaryHeap<PoolItem> = BinaryHeap::new();
        let start = 0u32;
        visited.insert(start);
        let d0 = self.dist_to(start, query, metric, &mut scratch);
        frontier.push(DistItem { dist: d0, idx: start });
        pool.push(PoolItem { dist: d0, idx: start });
        while let Some(cur) = frontier.pop() {
            let worst = pool.peek().map(|i| i.dist).unwrap_or(f32::INFINITY);
            if cur.dist > worst && pool.len() >= ef {
                break;
            }
            for &nb in self.neighbors_of(cur.idx as usize) {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.dist_to(nb, query, metric, &mut scratch);
                let worst_now = pool.peek().map(|i| i.dist).unwrap_or(f32::INFINITY);
                if pool.len() < ef || d < worst_now {
                    frontier.push(DistItem { dist: d, idx: nb });
                    pool.push(PoolItem { dist: d, idx: nb });
                    if pool.len() > ef {
                        pool.pop();
                    }
                }
            }
        }
        let mut out: Vec<(NodeId, f32)> = pool
            .into_iter()
            .map(|i| (self.node_ids[i.idx as usize], i.dist))
            .collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(count);
        out
    }

    /// Serialize the compact sidecar form:
    ///
    /// ```text
    /// "IZCG" | version u8=1 | dim u32 | metric u8 | degree u32 | n u32
    /// | node_ids u32*n | centroids_f16 u16*n*dim | neighbors u32*n*degree
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let n = self.node_ids.len();
        let mut buf = Vec::with_capacity(
            4 + 1 + 4 + 1 + 4 + 4 + n * 4 + self.centroids_f16.len() * 2 + self.neighbors.len() * 4,
        );
        buf.extend_from_slice(b"IZCG");
        buf.push(1u8);
        buf.extend_from_slice(&(self.dim as u32).to_le_bytes());
        buf.push(self.metric.as_u8());
        buf.extend_from_slice(&(self.degree as u32).to_le_bytes());
        buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &id in &self.node_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &bits in &self.centroids_f16 {
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        for &nb in &self.neighbors {
            buf.extend_from_slice(&nb.to_le_bytes());
        }
        buf
    }

    /// Decode a sidecar produced by [`CentroidGraph::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let corrupt = |what: &str| {
            TreeError::CorruptedData(format!("centroid graph sidecar: {what}"))
        };
        if bytes.len() < 18 || &bytes[0..4] != b"IZCG" {
            return Err(corrupt("bad magic or truncated header"));
        }
        if bytes[4] != 1 {
            return Err(corrupt(&format!("unsupported version {}", bytes[4])));
        }
        let dim = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let metric = DistanceMetric::from_u8(bytes[9])?;
        let degree = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
        if dim == 0 || degree == 0 {
            return Err(corrupt("zero dim or degree"));
        }
        let expected = 18 + n * 4 + n * dim * 2 + n * degree * 4;
        if bytes.len() != expected {
            return Err(corrupt(&format!(
                "expected {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let mut off = 18;
        let mut node_ids = Vec::with_capacity(n);
        for _ in 0..n {
            node_ids.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        let mut centroids_f16 = Vec::with_capacity(n * dim);
        for _ in 0..n * dim {
            centroids_f16.push(u16::from_le_bytes([
                bytes[off],
                bytes[off + 1],
            ]));
            off += 2;
        }
        let mut neighbors = Vec::with_capacity(n * degree);
        for _ in 0..n * degree {
            neighbors.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        for &nb in &neighbors {
            if nb != NO_NEIGHBOR && nb as usize >= n {
                return Err(corrupt("neighbor index out of range"));
            }
        }
        Ok(Self {
            dim,
            metric,
            degree,
            node_ids,
            centroids_f16,
            neighbors,
        })
    }
}

/// Greedy beam search restricted to the first `prefix` graph nodes (build phase).
fn beam_search_prefix(
    centroids: &[f32],
    adj: &[Vec<u32>],
    dim: usize,
    metric: DistanceMetric,
    query: &[f32],
    ef: usize,
    prefix: usize,
) -> Vec<(u32, f32)> {
    if prefix == 0 {
        return Vec::new();
    }
    let dist_of = |idx: u32| -> f32 {
        search_distance(
            metric,
            query,
            &centroids[idx as usize * dim..(idx as usize + 1) * dim],
        )
    };
    let mut visited: HashSet<u32> = HashSet::new();
    let mut frontier: BinaryHeap<DistItem> = BinaryHeap::new();
    let mut pool: BinaryHeap<PoolItem> = BinaryHeap::new();
    let start = 0u32;
    visited.insert(start);
    let d0 = dist_of(start);
    frontier.push(DistItem { dist: d0, idx: start });
    pool.push(PoolItem { dist: d0, idx: start });
    while let Some(cur) = frontier.pop() {
        let worst = pool.peek().map(|i| i.dist).unwrap_or(f32::INFINITY);
        if cur.dist > worst && pool.len() >= ef {
            break;
        }
        for &nb in &adj[cur.idx as usize] {
            if nb as usize >= prefix || !visited.insert(nb) {
                continue;
            }
            let d = dist_of(nb);
            let worst_now = pool.peek().map(|i| i.dist).unwrap_or(f32::INFINITY);
            if pool.len() < ef || d < worst_now {
                frontier.push(DistItem { dist: d, idx: nb });
                pool.push(PoolItem { dist: d, idx: nb });
                if pool.len() > ef {
                    pool.pop();
                }
            }
        }
    }
    let mut out: Vec<(u32, f32)> = pool.into_iter().map(|i| (i.idx, i.dist)).collect();
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Add the `b -> a` direction of a bidirectional edge, pruning `a`'s list to the
/// `degree` nearest neighbours (including the new edge).
fn add_bidirectional(
    adj: &mut [Vec<u32>],
    centroids: &[f32],
    dim: usize,
    metric: DistanceMetric,
    degree: usize,
    a: usize,
    b: usize,
) {
    if !adj[a].iter().any(|&n| n as usize == b) {
        adj[a].push(b as u32);
    }
    if adj[a].len() > degree {
        let ca = &centroids[a * dim..(a + 1) * dim];
        let mut scored: Vec<(f32, u32)> = adj[a]
            .iter()
            .map(|&n| {
                let cn = &centroids[n as usize * dim..(n as usize + 1) * dim];
                (search_distance(metric, ca, cn), n)
            })
            .collect();
        scored.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
        scored.truncate(degree);
        adj[a] = scored.into_iter().map(|(_, n)| n).collect();
    }
}
