//! Contiguous sealed-segment vector chunk codec for `cf_vector_chunks`.
//!
//! Each chunk packs up to `VECTOR_CHUNK_SIZE` (64) contiguous `f32` vectors in little-endian
//! byte order, followed by an 8-byte little-endian `u64` presence bitmask.

use izzydb_core::config::VECTOR_CHUNK_SIZE;
use izzydb_core::error::{Result, TreeError};

#[cfg(not(target_endian = "little"))]
use crate::node::encode_f32_slice;

/// Incremental encoder for one `cf_vector_chunks` value holding up to `VECTOR_CHUNK_SIZE` vectors.
///
/// Used at segment seal, compaction, and bulk import to pack sealed segment vectors into
/// contiguous blobs so rerank reads one chunk per cluster neighborhood instead of one key per row.
///
/// ```text
/// [slot 0: dim * 4B] [slot 1: dim * 4B] ... [slot len-1: dim * 4B] [presence_mask: u64 LE]
/// ```
pub struct VectorChunkBuilder {
    /// Vector dimensionality (`f32` elements per vector).
    dim: usize,
    /// Byte length of one vector (`dim * 4`).
    stride: usize,
    /// Reusable staging buffer holding contiguous slot bytes.
    buf: Vec<u8>,
    /// Bit `i` is set iff slot `i` contains a vector.
    mask: u64,
    /// Number of row slots appended to this chunk (`0..=VECTOR_CHUNK_SIZE`).
    len: usize,
}

impl VectorChunkBuilder {
    /// Create a builder for vectors of dimensionality `dim`.
    pub fn new(dim: usize) -> Self {
        let stride = dim * 4;
        Self {
            dim,
            stride,
            buf: Vec::with_capacity(VECTOR_CHUNK_SIZE * stride + 8),
            mask: 0,
            len: 0,
        }
    }

    /// Reset the builder for the next chunk, keeping its allocated buffer.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.mask = 0;
        self.len = 0;
    }

    /// Number of slots currently accumulated in the chunk.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if no slots have been pushed to the current chunk.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append a present vector as little-endian `f32` bytes.
    #[inline]
    pub fn push_present(&mut self, vec: &[f32]) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            self.buf.reserve(VECTOR_CHUNK_SIZE * self.stride + 8);
        }
        #[cfg(target_endian = "little")]
        {
            self.buf.extend_from_slice(bytemuck::cast_slice(vec));
        }
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.extend_from_slice(&encode_f32_slice(vec));
        }
        self.mask |= 1u64 << self.len;
        self.len += 1;
    }

    /// Append a present vector from already-encoded little-endian `f32` bytes.
    #[inline]
    pub fn push_present_bytes(&mut self, vec_bytes: &[u8]) {
        debug_assert_eq!(vec_bytes.len(), self.stride);
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            self.buf.reserve(VECTOR_CHUNK_SIZE * self.stride + 8);
        }
        self.buf.extend_from_slice(vec_bytes);
        self.mask |= 1u64 << self.len;
        self.len += 1;
    }

    /// Append an absent/tombstoned slot (zero-filled, presence bit left `0`).
    #[inline]
    pub fn push_absent(&mut self) {
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            self.buf.reserve(VECTOR_CHUNK_SIZE * self.stride + 8);
        }
        self.buf.resize(self.buf.len() + self.stride, 0);
        self.len += 1;
    }

    /// Finalize and return the encoded chunk blob if at least one slot has a vector,
    /// then reset the builder for reuse.
    pub fn finish(&mut self) -> Option<Vec<u8>> {
        if self.len == 0 || self.mask == 0 || self.dim == 0 {
            self.clear();
            return None;
        }
        self.buf.extend_from_slice(&self.mask.to_le_bytes());
        let out = std::mem::take(&mut self.buf);
        self.mask = 0;
        self.len = 0;
        Some(out)
    }
}

/// Zero-copy reader over a `cf_vector_chunks` value blob.
///
/// Validates the trailing `u64` presence mask and chunk byte length once, then slices
/// individual slot vectors directly out of a RocksDB pinned slice without copying.
///
/// ```text
/// let view = VectorChunkView::parse(pinned_slice, dim)?;
/// if let Some(vec_bytes) = view.vector_bytes(slot) { ... }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct VectorChunkView<'a> {
    /// Raw chunk payload bytes (vector slots followed by 8-byte LE presence mask).
    bytes: &'a [u8],
    /// Byte length of a single vector (`dim * 4`).
    stride: usize,
    /// Number of row slots encoded in this chunk (`1..=VECTOR_CHUNK_SIZE`).
    chunk_len: usize,
    /// Bit `i` is set iff slot `i` has a valid vector.
    mask: u64,
}

impl<'a> VectorChunkView<'a> {
    /// Parse and validate a `cf_vector_chunks` value blob for dimensionality `dim`.
    #[inline]
    pub fn parse(bytes: &'a [u8], dim: usize) -> Result<Self> {
        let stride = dim.checked_mul(4).unwrap_or(0);
        if stride == 0 || bytes.len() < 8 + stride {
            return Err(TreeError::CorruptedData(format!(
                "vector chunk too small ({} bytes) for dim {dim}",
                bytes.len()
            )));
        }
        let payload_len = bytes.len() - 8;
        if !payload_len.is_multiple_of(stride) {
            return Err(TreeError::CorruptedData(format!(
                "vector chunk payload {payload_len} not divisible by stride {stride}"
            )));
        }
        let chunk_len = payload_len / stride;
        if chunk_len == 0 || chunk_len > VECTOR_CHUNK_SIZE {
            return Err(TreeError::CorruptedData(format!(
                "vector chunk len {chunk_len} out of 1..={VECTOR_CHUNK_SIZE}"
            )));
        }
        let mask = u64::from_le_bytes(bytes[payload_len..].try_into().unwrap());
        if mask == 0 {
            return Err(TreeError::CorruptedData(
                "vector chunk stored with empty presence mask".into(),
            ));
        }
        if chunk_len < VECTOR_CHUNK_SIZE && (mask >> chunk_len) != 0 {
            return Err(TreeError::CorruptedData(format!(
                "vector chunk mask {mask:#x} has out-of-range bits for len {chunk_len}"
            )));
        }
        Ok(Self {
            bytes,
            stride,
            chunk_len,
            mask,
        })
    }

    /// Number of row slots covered by this chunk (`1..=VECTOR_CHUNK_SIZE`).
    #[inline]
    pub fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    /// Bitmask of present vector slots (`bit i` corresponds to slot `i`).
    #[inline]
    pub fn mask(&self) -> u64 {
        self.mask
    }

    /// Return `true` if `slot` is within bounds and has a stored vector.
    #[inline]
    pub fn has_vector(&self, slot: usize) -> bool {
        slot < self.chunk_len && ((self.mask >> slot) & 1) != 0
    }

    /// Return the little-endian `f32` byte slice for `slot` if present.
    #[inline]
    pub fn vector_bytes(&self, slot: usize) -> Option<&'a [u8]> {
        if !self.has_vector(slot) {
            return None;
        }
        let off = slot * self.stride;
        Some(&self.bytes[off..off + self.stride])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::decode_f32_slice;

    #[test]
    fn builder_and_view_round_trip_partial_sparse_and_full() {
        let dim = 4;
        let mut b = VectorChunkBuilder::new(dim);

        // Empty chunk yields None.
        assert!(b.finish().is_none());

        // All-absent chunk yields None.
        for _ in 0..5 {
            b.push_absent();
        }
        assert!(b.finish().is_none());

        // Sparse partial chunk.
        b.push_absent();
        b.push_present(&[1.0, 2.0, 3.0, 4.0]);
        b.push_absent();
        b.push_present(&[5.0, 6.0, 7.0, 8.0]);
        let blob = b.finish().expect("non-empty sparse chunk");
        let view = VectorChunkView::parse(&blob, dim).unwrap();
        assert_eq!(view.chunk_len(), 4);
        assert_eq!(view.mask(), 0b1010);
        assert!(!view.has_vector(0));
        assert!(view.has_vector(1));
        assert!(!view.has_vector(2));
        assert!(view.has_vector(3));
        assert!(!view.has_vector(4));
        assert_eq!(
            decode_f32_slice(view.vector_bytes(1).unwrap(), dim).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            decode_f32_slice(view.vector_bytes(3).unwrap(), dim).unwrap(),
            vec![5.0, 6.0, 7.0, 8.0]
        );

        // Full 64-slot chunk.
        for i in 0..VECTOR_CHUNK_SIZE {
            b.push_present(&[i as f32, 0.0, 0.0, 1.0]);
        }
        let full_blob = b.finish().expect("full chunk");
        let full_view = VectorChunkView::parse(&full_blob, dim).unwrap();
        assert_eq!(full_view.chunk_len(), VECTOR_CHUNK_SIZE);
        assert_eq!(full_view.mask(), u64::MAX);
        assert_eq!(
            decode_f32_slice(full_view.vector_bytes(63).unwrap(), dim).unwrap(),
            vec![63.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn view_rejects_corrupt_blobs() {
        assert!(VectorChunkView::parse(&[0u8; 8], 4).is_err());
        assert!(VectorChunkView::parse(&[0u8; 25], 4).is_err());
        // Valid size for 2 slots, but zero mask.
        assert!(VectorChunkView::parse(&[0u8; 2 * 16 + 8], 4).is_err());
        // Valid size for 2 slots, but out-of-range mask bit 2 set.
        let mut bad_mask = vec![0u8; 2 * 16 + 8];
        bad_mask[32..40].copy_from_slice(&0b100u64.to_le_bytes());
        assert!(VectorChunkView::parse(&bad_mask, 4).is_err());
    }
}
