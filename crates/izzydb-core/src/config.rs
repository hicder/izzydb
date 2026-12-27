use std::fmt;

use crate::error::{Result, TreeError};

/// External document identifier (user primary key).
pub type DocId = u64;

/// Monotonic segment identifier (never reused).
pub type SegmentId = u32;

/// Dense, append-only local row identifier within a segment (`< MAX_SEGMENT_ROWS`).
pub type LocalId = u32;

/// Internal tree node identifier.
pub type NodeId = u32;

/// Compact numeric identifier assigned to each attribute in a [`CollectionSchema`](crate::schema::CollectionSchema).
pub type AttrId = u16;

/// Unique numeric identifier assigned to each `(AttrId, token)` term in the FTS inverted index.
pub type TermId = u32;


/// Universal 256-row block granularity (FTS posting blocks, doc lengths, column blocks, `RowId -> DocId` blocks).
pub const ROW_BLOCK_SIZE: usize = 256;

/// Alias for [`ROW_BLOCK_SIZE`] used by FTS block structures.
pub const FTS_BLOCK_SIZE: usize = ROW_BLOCK_SIZE;

/// Number of 256-row blocks per FTS skip summary chunk.
pub const FTS_SKIP_CHUNK_SIZE: usize = 256;

/// Number of contiguous rows packed into one sealed-segment vector chunk (`cf_slabs` `0x02`).
///
/// 8-slot chunks (`8 × dim × elem_bytes + 1 B` presence mask) fit a handful of
/// scattered rerank reads into a single 4 KiB SSD page while cutting read
/// amplification 8× versus the former 64-slot slabs.
pub const VECTOR_CHUNK_SIZE: usize = 8;

/// Number of contiguous rows packed into one sealed-segment RaBitQ code chunk (`cf_slabs` `0x04`).
pub const RABITQ_CHUNK_SIZE: usize = 256;

/// Hard cap on rows per segment (`2^20 = 1,048,576`, at most 4,096 blocks).
pub const MAX_SEGMENT_ROWS: u32 = 1 << 20;

/// Default row count threshold at which an open segment is sealed (`256 * 256 = 65,536`).
pub const DEFAULT_SEAL_ROWS: u32 = 65_536;

/// Internal segment-addressed row coordinate: `(segment_id << 32) | local_id`.
///
/// Numeric ordering is segment-major (`(segment_id, local_id)` ascending).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct RowId(pub u64);

impl RowId {
    #[inline]
    pub const fn new(seg: SegmentId, local: LocalId) -> Self {
        Self(((seg as u64) << 32) | (local as u64))
    }

    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn seg(self) -> SegmentId {
        (self.0 >> 32) as SegmentId
    }

    #[inline]
    pub const fn local(self) -> LocalId {
        self.0 as LocalId
    }

    #[inline]
    pub const fn block(self) -> RowBlock {
        RowBlock::new(self.seg(), self.local() >> 8)
    }

    #[inline]
    pub const fn block_idx(self) -> u32 {
        self.local() >> 8
    }

    #[inline]
    pub const fn slot(self) -> u8 {
        (self.local() & 0xFF) as u8
    }

    /// Vector chunk index (`local / VECTOR_CHUNK_SIZE`) within this segment.
    #[inline]
    pub const fn vector_chunk_idx(self) -> u32 {
        self.local() / (VECTOR_CHUNK_SIZE as u32)
    }

    /// Slot offset (`local % VECTOR_CHUNK_SIZE`) within the row's vector chunk.
    #[inline]
    pub const fn vector_chunk_slot(self) -> usize {
        (self.local() % (VECTOR_CHUNK_SIZE as u32)) as usize
    }

    /// RaBitQ chunk index (`local / RABITQ_CHUNK_SIZE`) within this segment.
    #[inline]
    pub const fn rabitq_chunk_idx(self) -> u32 {
        self.local() / (RABITQ_CHUNK_SIZE as u32)
    }

    /// Slot offset (`local % RABITQ_CHUNK_SIZE`) within the row's RaBitQ chunk.
    #[inline]
    pub const fn rabitq_chunk_slot(self) -> usize {
        (self.local() % (RABITQ_CHUNK_SIZE as u32)) as usize
    }

    #[inline]
    pub const fn to_be_bytes(self) -> [u8; 8] {
        self.0.to_be_bytes()
    }

    #[inline]
    pub const fn from_be_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_be_bytes(bytes))
    }

    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    #[inline]
    pub const fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(bytes))
    }
}

impl fmt::Debug for RowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RowId({}, {})", self.seg(), self.local())
    }
}

impl fmt::Display for RowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.seg(), self.local())
    }
}

/// 256-row block coordinate within a segment: `(segment_id << 32) | block_idx`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct RowBlock(pub u64);

impl RowBlock {
    #[inline]
    pub const fn new(seg: SegmentId, block: u32) -> Self {
        Self(((seg as u64) << 32) | (block as u64))
    }

    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn seg(self) -> SegmentId {
        (self.0 >> 32) as SegmentId
    }

    #[inline]
    pub const fn block(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub const fn chunk(self) -> SkipChunk {
        SkipChunk::new(self.seg(), self.block() >> 8)
    }

    #[inline]
    pub const fn chunk_idx(self) -> u32 {
        self.block() >> 8
    }

    #[inline]
    pub const fn rel_block(self) -> u8 {
        (self.block() & 0xFF) as u8
    }

    #[inline]
    pub const fn row(self, slot: u8) -> RowId {
        RowId::new(self.seg(), (self.block() << 8) | (slot as u32))
    }

    #[inline]
    pub const fn to_be_bytes(self) -> [u8; 8] {
        self.0.to_be_bytes()
    }

    #[inline]
    pub const fn from_be_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_be_bytes(bytes))
    }
}

impl fmt::Debug for RowBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RowBlock({}, {})", self.seg(), self.block())
    }
}

/// 256-block FTS skip chunk coordinate within a segment: `(segment_id << 32) | chunk_idx`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct SkipChunk(pub u64);

impl SkipChunk {
    #[inline]
    pub const fn new(seg: SegmentId, chunk: u32) -> Self {
        Self(((seg as u64) << 32) | (chunk as u64))
    }

    #[inline]
    pub const fn seg(self) -> SegmentId {
        (self.0 >> 32) as SegmentId
    }

    #[inline]
    pub const fn chunk(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub const fn block(self, rel_block: u8) -> RowBlock {
        RowBlock::new(self.seg(), (self.chunk() << 8) | (rel_block as u32))
    }

    #[inline]
    pub const fn to_be_bytes(self) -> [u8; 8] {
        self.0.to_be_bytes()
    }

    #[inline]
    pub const fn from_be_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_be_bytes(bytes))
    }
}

impl fmt::Debug for SkipChunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SkipChunk({}, {})", self.seg(), self.chunk())
    }
}

/// Segment lifecycle configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentConfig {
    /// Maximum rows appended to an open segment before it is sealed.
    pub seal_rows: u32,
    /// If `true`, sealing skips building `cf_columns` inline and defers it to `maintenance()`.
    pub defer_column_build: bool,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        Self {
            seal_rows: DEFAULT_SEAL_ROWS,
            defer_column_build: false,
        }
    }
}

impl SegmentConfig {
    pub fn new(seal_rows: u32) -> Self {
        Self {
            seal_rows,
            defer_column_build: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.seal_rows == 0 || self.seal_rows > MAX_SEGMENT_ROWS {
            return Err(TreeError::InvalidConfig(format!(
                "seal_rows must be in 1..={MAX_SEGMENT_ROWS}, got {}",
                self.seal_rows
            )));
        }
        Ok(())
    }
}

/// Iterate over each set bit index (`0..=255`) in a 256-bit `[u64; 4]` block mask in ascending order.
#[inline]
pub fn for_each_set_bit_256(mask: &[u64; 4], mut f: impl FnMut(u8)) {
    for (w, &bits) in mask.iter().enumerate() {
        let mut b = bits;
        while b != 0 {
            let bit = b.trailing_zeros() as usize;
            b &= b - 1;
            f(((w << 6) | bit) as u8);
        }
    }
}

/// Distance metric used for clustering and nearest neighbor search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DistanceMetric {
    /// Squared Euclidean distance: `sum((a[i] - b[i])^2)`.
    L2Squared = 0,
    /// Cosine distance: `1.0 - dot(a, b)` on L2-normalized vectors.
    Cosine = 1,
    /// Maximum inner product distance: `-dot(a, b)` (smaller is closer).
    DotProduct = 2,
}

impl DistanceMetric {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(val: u8) -> Result<Self> {
        match val {
            0 => Ok(Self::L2Squared),
            1 => Ok(Self::Cosine),
            2 => Ok(Self::DotProduct),
            other => Err(TreeError::CorruptedData(format!(
                "unknown DistanceMetric byte: {other}"
            ))),
        }
    }
}

/// Persisted element encoding of exact vectors in `cf_slabs` 0x03 (open) / 0x02 (sealed chunks).
///
/// Chosen per collection via [`TreeConfig::vector_storage_dtype`] and persisted in
/// [`AnnMeta`](izzydb_storage::node::AnnMeta); `F32` is the exact default and
/// `F16` halves vector storage at a small relative-precision cost.
///
/// ```text
/// let cfg = TreeConfig::new(96, DistanceMetric::L2Squared)
///     .with_vector_storage_dtype(VectorStorageDtype::F16);
/// assert_eq!(VectorStorageDtype::F16.vec_bytes(96), 192);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum VectorStorageDtype {
    /// IEEE-754 binary32 (`4` bytes per component), the default exact encoding.
    #[default]
    F32 = 0,
    /// IEEE-754 binary16 (`2` bytes per component) with nearest-even rounding.
    F16 = 1,
}

impl VectorStorageDtype {
    /// Persisted one-byte discriminant.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a persisted discriminant, rejecting unknown values as corruption.
    #[inline]
    pub fn from_u8(val: u8) -> Result<Self> {
        match val {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            other => Err(TreeError::CorruptedData(format!(
                "unknown VectorStorageDtype byte: {other}"
            ))),
        }
    }

    /// Bytes per vector component in this encoding.
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Encoded byte length of one vector of dimensionality `dim`.
    #[inline]
    pub const fn vec_bytes(self, dim: usize) -> usize {
        dim * self.elem_bytes()
    }
}

/// Configuration for a clustering tree database.
///
/// Controls vector geometry, on-disk vector storage dtype, RaBitQ leaf precision,
/// tree fanout/leaf bounds, multi-assignment replication, and LIRE reassignment.
///
/// ```text
/// let cfg = TreeConfig::new(96, DistanceMetric::L2Squared)
///     .with_vector_storage_dtype(VectorStorageDtype::F16)
///     .with_rabitq_bits(2);
/// cfg.validate()?;
/// ```
#[derive(Debug, Clone)]
pub struct TreeConfig {
    /// Vector dimensionality.
    pub dim: usize,
    /// Similarity/distance metric.
    pub metric: DistanceMetric,
    /// On-disk vector element dtype for `cf_slabs` 0x02 chunks (`F32` default, opt-in `F16`).
    pub vector_storage_dtype: VectorStorageDtype,
    /// RaBitQ code precision persisted in leaves (`1` default, `2` opt-in extended code).
    pub rabitq_bits: u8,

    /// Minimum number of children in a non-root internal node.
    pub min_internal_fanout: usize,
    /// Maximum number of children in an internal node before splitting.
    pub max_internal_fanout: usize,

    /// Minimum number of vectors in a non-root leaf node.
    pub min_leaf_size: usize,
    /// Maximum number of vectors in a leaf node before splitting.
    pub max_leaf_size: usize,

    /// Beam width used per level when routing vectors during `add_leaf`.
    pub insert_beam_width: usize,
    /// Number of neighbor leaves checked during SPFresh LIRE boundary reassignment.
    pub lire_neighbor_count: usize,
    /// Whether to run SPFresh LIRE boundary reassignment after leaf splits.
    pub enable_lire: bool,
    /// Skip propagating centroid updates upward when drift <= this threshold.
    pub centroid_drift_eps: f32,
    /// Maximum leaf placements per vector (`1` disables multi-assignment replication).
    pub max_replicas: u8,
    /// SPANN-style relative distance threshold for boundary replication (`0.0` disables).
    pub boundary_epsilon: f32,
    /// SOAR orthogonality-amplification penalty weight (`0.0` disables).
    pub soar_lambda: f32,
    /// Apply RNG pruning when selecting a third or later replica.
    pub enable_rng_pruning: bool,
}

impl TreeConfig {
    /// Create a configuration with default ~100x fanout bounds for the given dimension and metric.
    pub fn new(dim: usize, metric: DistanceMetric) -> Self {
        Self {
            dim,
            metric,
            vector_storage_dtype: VectorStorageDtype::F32,
            rabitq_bits: 1,
            min_internal_fanout: 32,
            max_internal_fanout: 160,
            min_leaf_size: 32,
            max_leaf_size: 160,
            insert_beam_width: 4,
            lire_neighbor_count: 8,
            enable_lire: true,
            centroid_drift_eps: 1e-3,
            max_replicas: 1,
            boundary_epsilon: 0.0,
            soar_lambda: 0.0,
            enable_rng_pruning: false,
        }
    }

    /// Large-scale preset for billion-scale collections: bigger posting-list leaves,
    /// a shallower 3-level tree, and boundary/SOAR multi-assignment enabled.
    ///
    /// ```text
    /// let cfg = TreeConfig::large_scale(96, DistanceMetric::L2Squared);
    /// assert_eq!(cfg.max_leaf_size, 1024);
    /// assert_eq!(cfg.max_replicas, 3);
    /// ```
    pub fn large_scale(dim: usize, metric: DistanceMetric) -> Self {
        Self {
            dim,
            metric,
            vector_storage_dtype: VectorStorageDtype::F32,
            rabitq_bits: 1,
            min_internal_fanout: 64,
            max_internal_fanout: 256,
            min_leaf_size: 256,
            max_leaf_size: 1024,
            insert_beam_width: 8,
            lire_neighbor_count: 16,
            enable_lire: true,
            centroid_drift_eps: 1e-3,
            max_replicas: 3,
            boundary_epsilon: 0.35,
            soar_lambda: 1.0,
            enable_rng_pruning: true,
        }
    }

    /// Override leaf size bounds.
    pub fn with_leaf_bounds(mut self, min_leaf_size: usize, max_leaf_size: usize) -> Self {
        self.min_leaf_size = min_leaf_size;
        self.max_leaf_size = max_leaf_size;
        self
    }

    /// Override internal-node fanout bounds.
    pub fn with_internal_fanout(mut self, min_internal_fanout: usize, max_internal_fanout: usize) -> Self {
        self.min_internal_fanout = min_internal_fanout;
        self.max_internal_fanout = max_internal_fanout;
        self
    }

    /// Configure boundary/SOAR multi-assignment replication.
    pub fn with_replication(
        mut self,
        max_replicas: u8,
        boundary_epsilon: f32,
        soar_lambda: f32,
        enable_rng_pruning: bool,
    ) -> Self {
        self.max_replicas = max_replicas;
        self.boundary_epsilon = boundary_epsilon;
        self.soar_lambda = soar_lambda;
        self.enable_rng_pruning = enable_rng_pruning;
        self
    }

    /// Override the persisted vector storage element dtype (`F32` default or `F16`).
    pub fn with_vector_storage_dtype(mut self, dtype: VectorStorageDtype) -> Self {
        self.vector_storage_dtype = dtype;
        self
    }

    /// Override the RaBitQ leaf code precision (`1` default or `2` extended inline code).
    pub fn with_rabitq_bits(mut self, bits: u8) -> Self {
        self.rabitq_bits = bits;
        self
    }

    /// Hard per-leaf entry cap accounting for replicated entries: `ceil(max_leaf_size * 1.5)`.
    pub fn leaf_replica_cap(&self) -> usize {
        leaf_replica_cap(self.max_leaf_size)
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return Err(TreeError::InvalidConfig("dim must be > 0".into()));
        }
        if self.rabitq_bits != 1 && self.rabitq_bits != 2 {
            return Err(TreeError::InvalidConfig(format!(
                "rabitq_bits must be 1 or 2, got {}",
                self.rabitq_bits
            )));
        }
        if self.min_leaf_size < 1 {
            return Err(TreeError::InvalidConfig(
                "min_leaf_size must be >= 1".into(),
            ));
        }
        if self.min_internal_fanout < 2 {
            return Err(TreeError::InvalidConfig(
                "min_internal_fanout must be >= 2".into(),
            ));
        }
        if self.min_leaf_size * 2 >= self.max_leaf_size {
            return Err(TreeError::InvalidConfig(format!(
                "min_leaf_size * 2 ({}) must be < max_leaf_size ({}) to avoid split/merge oscillation",
                self.min_leaf_size * 2,
                self.max_leaf_size
            )));
        }
        if self.min_internal_fanout * 2 >= self.max_internal_fanout {
            return Err(TreeError::InvalidConfig(format!(
                "min_internal_fanout * 2 ({}) must be < max_internal_fanout ({}) to avoid split/merge oscillation",
                self.min_internal_fanout * 2,
                self.max_internal_fanout
            )));
        }
        if self.insert_beam_width == 0 {
            return Err(TreeError::InvalidConfig(
                "insert_beam_width must be >= 1".into(),
            ));
        }
        if !self.centroid_drift_eps.is_finite() || self.centroid_drift_eps < 0.0 {
            return Err(TreeError::InvalidConfig(
                "centroid_drift_eps must be finite and >= 0.0".into(),
            ));
        }
        if !(1..=8).contains(&self.max_replicas) {
            return Err(TreeError::InvalidConfig(format!(
                "max_replicas must be in 1..=8, got {}",
                self.max_replicas
            )));
        }
        if !self.boundary_epsilon.is_finite() || self.boundary_epsilon < 0.0 {
            return Err(TreeError::InvalidConfig(
                "boundary_epsilon must be finite and >= 0.0".into(),
            ));
        }
        if !self.soar_lambda.is_finite() || self.soar_lambda < 0.0 {
            return Err(TreeError::InvalidConfig(
                "soar_lambda must be finite and >= 0.0".into(),
            ));
        }
        Ok(())
    }
}

/// Hard per-leaf entry cap accounting for replicated entries: `ceil(max_leaf_size * 1.5)`
/// (never below `max_leaf_size`).
pub fn leaf_replica_cap(max_leaf_size: usize) -> usize {
    max_leaf_size.max(max_leaf_size.saturating_mul(3).div_ceil(2))
}

/// Select secondary replica leaves for `vec` from nearby candidate leaves.
///
/// `candidates` holds `(leaf_id, distance)` pairs (any order) and `centroids` is the flat
/// row-major `[candidates.len() * dim]` centroid slice aligned with `candidates`.
/// The nearest candidate is the primary and is never returned. Qualifying secondaries must
/// satisfy the boundary rule `d_j <= d_0 + boundary_epsilon * max(|d_0|, 1e-12)`; they are
/// then ranked by SOAR score `d_j + soar_lambda * (<r0_hat, x - c_j>)^2` (plain distance when
/// `soar_lambda == 0`) and, when RNG pruning is enabled, additionally required to be closer
/// to `x` than to every already-selected centroid (primary included).
///
/// ```text
/// // x is equidistant from leaves 10 and 11, far from 12: only 11 qualifies.
/// let secondaries = select_secondary_leaves(&x, &[(10, 1.0), (11, 1.1), (12, 5.0)],
///     &centroids, dim, DistanceMetric::L2Squared, 2, 0.35, 1.0, true);
/// assert_eq!(secondaries, vec![11]);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn select_secondary_leaves(
    vec: &[f32],
    candidates: &[(NodeId, f32)],
    centroids: &[f32],
    dim: usize,
    metric: DistanceMetric,
    max_replicas: u8,
    boundary_epsilon: f32,
    soar_lambda: f32,
    enable_rng_pruning: bool,
) -> Vec<NodeId> {
    if max_replicas <= 1 || boundary_epsilon <= 0.0 || candidates.len() < 2 || dim == 0 {
        return Vec::new();
    }
    debug_assert_eq!(centroids.len(), candidates.len() * dim);
    debug_assert_eq!(vec.len(), dim);
    let primary_idx = candidates
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.1.total_cmp(&b.1.1).then_with(|| a.1.0.cmp(&b.1.0)))
        .map(|(i, _)| i)
        .expect("candidates non-empty");
    let d0 = candidates[primary_idx].1;
    let allowance = boundary_epsilon * d0.abs().max(1e-12);
    let primary_centroid = &centroids[primary_idx * dim..(primary_idx + 1) * dim];

    // Unit primary residual r0_hat = (x - c0) / ||x - c0|| for SOAR scoring.
    let mut r0_hat: Vec<f32> = Vec::new();
    if soar_lambda > 0.0 {
        let norm_sq: f32 = vec
            .iter()
            .zip(primary_centroid.iter())
            .map(|(&x, &c)| (x - c) * (x - c))
            .sum();
        if norm_sq > 0.0 {
            let inv = 1.0 / norm_sq.sqrt();
            r0_hat = vec
                .iter()
                .zip(primary_centroid.iter())
                .map(|(&x, &c)| (x - c) * inv)
                .collect();
        }
    }

    let mut scored: Vec<(f32, f32, NodeId, usize)> = Vec::new(); // (score, dist, id, idx)
    for (idx, &(id, d)) in candidates.iter().enumerate() {
        if idx == primary_idx || d - d0 > allowance {
            continue;
        }
        let score = if r0_hat.is_empty() {
            d
        } else {
            let cj = &centroids[idx * dim..(idx + 1) * dim];
            let proj: f32 = r0_hat
                .iter()
                .zip(vec.iter().zip(cj.iter()))
                .map(|(&r, (&x, &c))| r * (x - c))
                .sum();
            d + soar_lambda * proj * proj
        };
        scored.push((score, d, id, idx));
    }
    scored.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let limit = (max_replicas - 1) as usize;
    let mut selected: Vec<usize> = vec![primary_idx];
    let mut out: Vec<NodeId> = Vec::new();
    for (_, d, id, idx) in scored {
        if out.len() >= limit {
            break;
        }
        if enable_rng_pruning && max_replicas > 2 {
            let cj = &centroids[idx * dim..(idx + 1) * dim];
            let rng_ok = selected.iter().all(|&sel| {
                let cs = &centroids[sel * dim..(sel + 1) * dim];
                d < crate::metric::cluster_distance(metric, cj, cs)
            });
            if !rng_ok {
                continue;
            }
        }
        selected.push(idx);
        out.push(id);
    }
    out
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self::new(128, DistanceMetric::L2Squared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_scale_preset_and_validation() {
        let cfg = TreeConfig::large_scale(96, DistanceMetric::L2Squared);
        cfg.validate().unwrap();
        assert_eq!(cfg.min_leaf_size, 256);
        assert_eq!(cfg.max_leaf_size, 1024);
        assert_eq!(cfg.min_internal_fanout, 64);
        assert_eq!(cfg.max_internal_fanout, 256);
        assert_eq!(cfg.max_replicas, 3);
        assert_eq!(cfg.leaf_replica_cap(), 1536);
        let bad = TreeConfig::new(8, DistanceMetric::L2Squared).with_replication(0, 0.35, 1.0, true);
        assert!(bad.validate().is_err());
        let bad2 = TreeConfig::new(8, DistanceMetric::L2Squared).with_replication(9, 0.35, 1.0, true);
        assert!(bad2.validate().is_err());
        let bad3 = TreeConfig::new(8, DistanceMetric::L2Squared).with_rabitq_bits(3);
        assert!(bad3.validate().is_err());
        let f16 = TreeConfig::new(8, DistanceMetric::L2Squared)
            .with_vector_storage_dtype(VectorStorageDtype::F16)
            .with_rabitq_bits(2);
        f16.validate().unwrap();
        assert_eq!(f16.vector_storage_dtype, VectorStorageDtype::F16);
        assert_eq!(f16.rabitq_bits, 2);
        let small = TreeConfig::new(8, DistanceMetric::Cosine);
        assert_eq!(small.max_replicas, 1);
        assert_eq!(small.leaf_replica_cap(), 240);
    }

    #[test]
    fn secondary_selection_boundary_and_rng() {
        // dim=2; primary at origin, secondary near the boundary, far leaf excluded.
        let x = [0.1f32, 0.0];
        let centroids = [0.0f32, 0.0, 0.2, 0.0, 5.0, 5.0];
        let dist = |c: &[f32]| crate::metric::cluster_distance(DistanceMetric::L2Squared, &x, c);
        let d0 = dist(&centroids[0..2]);
        let d1 = dist(&centroids[2..4]);
        let d2 = dist(&centroids[4..6]);
        let cands = [(10u32, d0), (11u32, d1), (12u32, d2)];
        let got = select_secondary_leaves(&x, &cands, &centroids, 2, DistanceMetric::L2Squared, 2, 0.35, 0.0, false);
        assert!((d0 - 0.01).abs() < 1e-6);
        assert_eq!(got, vec![11]);
        // Disabled knobs select nothing.
        assert!(select_secondary_leaves(&x, &cands, &centroids, 2, DistanceMetric::L2Squared, 1, 0.35, 1.0, true).is_empty());
        assert!(select_secondary_leaves(&x, &cands, &centroids, 2, DistanceMetric::L2Squared, 3, 0.0, 1.0, true).is_empty());
    }
}
