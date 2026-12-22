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


const META_LEN: usize = 60;
const META_LEN_V1: usize = 51;
const INTERNAL_HEADER_LEN: usize = 24;
const LEAF_HEADER_LEN: usize = 24;

/// On-disk version of [`PackedLeafNode`](crate::node::PackedLeafNode) written by `encode`.
///
/// v4 (Fastscan) stores 32-wide transposed-nibble codes plus a stored per-slot
/// `f_error` array; v3 blobs remain readable (see [`LEAF_FORMAT_VERSION_V3`]).
pub const LEAF_FORMAT_VERSION: u8 = 4;

/// Previous leaf format (8-wide tiled 1-bit codes, no stored `f_error`); still readable.
pub const LEAF_FORMAT_VERSION_V3: u8 = 3;

/// On-disk version of [`PackedInternalNode`](crate::node::PackedInternalNode).
pub const INTERNAL_FORMAT_VERSION: u8 = 3;
