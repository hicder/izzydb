//! Global ANN tree metadata.

use izzydb_core::config::{DistanceMetric, NodeId};
use izzydb_core::error::{Result, TreeError};

use super::*;

/// Global ANN tree metadata persisted in `default[\x01ann_meta]`.
///
/// Tracks the tree root/shape, the RaBitQ seed, lazy-tombstone/vacuum counters, and
/// (v2) the total leaf slot-entry count and persisted multi-assignment replica cap.
///
/// ```text
/// AnnMeta { root_id: 1, root_level: 2, next_node_id: 99, dim: 96,
///           metric: L2Squared, num_vectors: 1000, rabitq_seed: 42, rabitq_bits: 1,
///           stale_rows: 0, vacuum_epoch: 0, vacuum_cursor: 0,
///           num_leaf_entries: 1500, max_replicas: 3 }
/// // 1000 live vectors placed as 1500 leaf entries (1.5x average replication).
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnMeta {
    /// Root node id of the ANN tree.
    pub root_id: NodeId,
    /// Root height (`0` when the root is a leaf).
    pub root_level: u8,
    /// Next unused node id.
    pub next_node_id: NodeId,
    /// Vector dimensionality.
    pub dim: u32,
    /// Distance metric.
    pub metric: DistanceMetric,
    /// Number of live vectors (distinct `RowId`s).
    pub num_vectors: u64,
    /// RaBitQ rotation seed.
    pub rabitq_seed: u64,
    /// RaBitQ bits per coordinate.
    pub rabitq_bits: u8,
    /// Tombstoned leaf slots pending vacuum (upper bound when `max_replicas > 1`).
    pub stale_rows: u64,
    /// Vacuum epoch counter.
    pub vacuum_epoch: u64,
    /// Resumable vacuum cursor (next leaf id to visit).
    pub vacuum_cursor: NodeId,
    /// Total leaf slot entries across all leaves (`num_vectors <= num_leaf_entries
    /// <= num_vectors * max_replicas` plus not-yet-vacuumed stale slots). Defaults to
    /// `num_vectors` when decoding v1 metadata.
    pub num_leaf_entries: u64,
    /// Persisted build/collection replication cap (`1` = single assignment; the default
    /// when decoding v1 metadata).
    pub max_replicas: u8,
}

/// Backward-compatible type alias for [`AnnMeta`].
pub type TreeMeta = AnnMeta;

impl AnnMeta {
    pub fn encode(&self) -> [u8; META_LEN] {
        let mut buf = [0u8; META_LEN];
        buf[0..4].copy_from_slice(&self.root_id.to_le_bytes());
        buf[4] = self.root_level;
        buf[5..9].copy_from_slice(&self.next_node_id.to_le_bytes());
        buf[9..13].copy_from_slice(&self.dim.to_le_bytes());
        buf[13] = self.metric.as_u8();
        buf[14..22].copy_from_slice(&self.num_vectors.to_le_bytes());
        buf[22..30].copy_from_slice(&self.rabitq_seed.to_le_bytes());
        buf[30] = self.rabitq_bits;
        buf[31..39].copy_from_slice(&self.stale_rows.to_le_bytes());
        buf[39..47].copy_from_slice(&self.vacuum_epoch.to_le_bytes());
        buf[47..51].copy_from_slice(&self.vacuum_cursor.to_le_bytes());
        buf[51..59].copy_from_slice(&self.num_leaf_entries.to_le_bytes());
        buf[59] = self.max_replicas;
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != META_LEN && bytes.len() != META_LEN_V1 {
            return Err(TreeError::CorruptedData(format!(
                "AnnMeta expected {META_LEN} (v2) or {META_LEN_V1} (v1) bytes, got {}",
                bytes.len()
            )));
        }
        let num_vectors = u64::from_le_bytes(bytes[14..22].try_into().unwrap());
        let (num_leaf_entries, max_replicas) = if bytes.len() == META_LEN {
            (
                u64::from_le_bytes(bytes[51..59].try_into().unwrap()),
                bytes[59],
            )
        } else {
            (num_vectors, 1)
        };
        Ok(Self {
            root_id: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            root_level: bytes[4],
            next_node_id: u32::from_le_bytes(bytes[5..9].try_into().unwrap()),
            dim: u32::from_le_bytes(bytes[9..13].try_into().unwrap()),
            metric: DistanceMetric::from_u8(bytes[13])?,
            num_vectors,
            rabitq_seed: u64::from_le_bytes(bytes[22..30].try_into().unwrap()),
            rabitq_bits: bytes[30],
            stale_rows: u64::from_le_bytes(bytes[31..39].try_into().unwrap()),
            vacuum_epoch: u64::from_le_bytes(bytes[39..47].try_into().unwrap()),
            vacuum_cursor: u32::from_le_bytes(bytes[47..51].try_into().unwrap()),
            num_leaf_entries,
            max_replicas,
        })
    }
}
