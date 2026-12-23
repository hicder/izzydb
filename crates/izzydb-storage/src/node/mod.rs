mod f32_codec;
mod flat;
mod graph;
mod internal;
mod leaf;
mod leaf_view;
mod meta;
#[cfg(test)]
mod tests;

pub use f32_codec::*;
pub use flat::*;
pub use graph::*;
pub use internal::*;
pub use leaf::*;
pub use leaf_view::*;
pub use meta::*;


const META_LEN: usize = 61;
const INTERNAL_HEADER_LEN: usize = 24;
const LEAF_HEADER_LEN: usize = 24;

/// On-disk version of [`PackedLeafNode`](crate::node::PackedLeafNode) written by `encode`.
///
/// v5 (compact Fastscan) stores compact segment-run or raw `row_ids`, `f16`/`f32`
/// per-slot factors and centroids, and optional 2-bit extended RaBitQ `ex_codes` +
/// `ex_scales`; legacy v3/v4 blobs are not readable.
pub const LEAF_FORMAT_VERSION: u8 = 5;

/// Header flag bit: `row_ids` are stored raw as `[u64; padded_slots]` instead of compact runs.
pub const LEAF_FLAG_ROW_IDS_RAW: u8 = 0x02;
/// Header flag bit: per-slot factors (`res_norm_sqs`, `scales`, `f_errors`, `ex_scales`)
/// are stored as `f32` instead of `f16`.
pub const LEAF_FLAG_FACTORS_F32: u8 = 0x04;
/// Header flag bit: optional 2-bit extended RaBitQ `ex_codes` + `ex_scales` sections follow
/// the rotated centroid.
pub const LEAF_FLAG_HAS_EX_CODES: u8 = 0x08;
/// Header flag bit: `centroid` and `rotated_centroid` are stored as `f32` instead of `f16`.
pub const LEAF_FLAG_CENTROIDS_F32: u8 = 0x10;

/// On-disk version of [`PackedInternalNode`](crate::node::PackedInternalNode).
pub const INTERNAL_FORMAT_VERSION: u8 = 3;
