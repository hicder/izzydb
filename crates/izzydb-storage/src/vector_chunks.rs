//! Contiguous sealed-segment vector chunk codec for `cf_vector_chunks`.
//!
//! Each chunk packs up to `VECTOR_CHUNK_SIZE` (8) contiguous stored-dtype vectors
//! (`F32` or `F16`, little-endian) followed by a 1-byte presence bitmask.

use izzydb_core::config::{DistanceMetric, VECTOR_CHUNK_SIZE, VectorStorageDtype};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::search_distance_storage_bytes;
use izzydb_core::simd::f32_to_f16_bits;

use crate::node::{decode_f16_slice, decode_f32_slice};

/// Borrowed bytes of one stored vector paired with the encoding needed to interpret them.
///
/// Open-segment `cf_vectors` rows are always `F32`; sealed `cf_vector_chunks` rows use
/// the collection's persisted [`VectorStorageDtype`] (which may be `F16`). Callers use
/// this wrapper so mixed open/sealed results are decoded or scored in the right dtype.
///
/// ```text
/// let vb = VectorBytes { bytes: &stored_f16_bytes, dtype: VectorStorageDtype::F16 };
/// let vec: Vec<f32> = vb.decode_f32(96)?;
/// let dist = vb.distance(DistanceMetric::L2Squared, query, 96)?;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorBytes<'a> {
    /// Raw little-endian vector component bytes (`dim * dtype.elem_bytes()` bytes).
    pub bytes: &'a [u8],
    /// Element encoding of `bytes`.
    pub dtype: VectorStorageDtype,
}

impl<'a> VectorBytes<'a> {
    /// Construct a borrowed vector view from raw bytes and its element dtype.
    #[inline]
    pub const fn new(bytes: &'a [u8], dtype: VectorStorageDtype) -> Self {
        Self { bytes, dtype }
    }

    /// Expected encoded byte length of one `dim`-dimensional vector in `dtype`.
    #[inline]
    pub const fn expected_len(dim: usize, dtype: VectorStorageDtype) -> usize {
        dtype.vec_bytes(dim)
    }

    /// Expected encoded byte length of this view for dimensionality `dim`.
    #[inline]
    pub const fn len_for_dim(&self, dim: usize) -> usize {
        Self::expected_len(dim, self.dtype)
    }

    /// Validate the byte length and decode the vector into an owned `Vec<f32>`.
    #[inline]
    pub fn decode_f32(&self, dim: usize) -> Result<Vec<f32>> {
        let expected = self.len_for_dim(dim);
        if self.bytes.len() != expected {
            return Err(TreeError::CorruptedData(format!(
                "vector payload expected {expected} bytes, got {}",
                self.bytes.len()
            )));
        }
        match self.dtype {
            VectorStorageDtype::F32 => decode_f32_slice(self.bytes, dim),
            VectorStorageDtype::F16 => decode_f16_slice(self.bytes, dim),
        }
    }

    /// Validate the byte length and decode the vector directly into `dst`.
    #[inline]
    pub fn decode_f32_into(&self, dim: usize, dst: &mut [f32]) -> Result<()> {
        let expected = self.len_for_dim(dim);
        if self.bytes.len() != expected {
            return Err(TreeError::CorruptedData(format!(
                "vector payload expected {expected} bytes, got {}",
                self.bytes.len()
            )));
        }
        if dst.len() != dim {
            return Err(TreeError::CorruptedData(format!(
                "vector decode destination expected {dim} values, got {}",
                dst.len()
            )));
        }
        crate::node::decode_vector_storage_into(self.bytes, self.dtype, dst)
    }

    /// Validate the byte length and compute the search distance from `q` to this vector.
    #[inline]
    pub fn distance(&self, metric: DistanceMetric, q: &[f32], dim: usize) -> Result<f32> {
        let expected = self.len_for_dim(dim);
        if self.bytes.len() != expected {
            return Err(TreeError::CorruptedData(format!(
                "vector payload expected {expected} bytes, got {}",
                self.bytes.len()
            )));
        }
        Ok(search_distance_storage_bytes(metric, q, self.bytes, self.dtype))
    }
}

/// Incremental encoder for one `cf_vector_chunks` value holding up to `VECTOR_CHUNK_SIZE` vectors.
///
/// Used at segment seal, compaction, and bulk import to pack sealed segment vectors into
/// contiguous blobs so rerank reads one small chunk per cluster neighborhood instead of one key per row.
///
/// ```text
/// [slot 0: dim * elem_bytes] ... [slot len-1: dim * elem_bytes] [presence_mask: u8]
/// ```
pub struct VectorChunkBuilder {
    /// Vector dimensionality (components per vector).
    dim: usize,
    /// Persisted element encoding of stored slots.
    dtype: VectorStorageDtype,
    /// Byte length of one encoded vector (`dim * dtype.elem_bytes()`).
    stride: usize,
    /// Reusable staging buffer holding contiguous slot bytes.
    buf: Vec<u8>,
    /// Bit `i` is set iff slot `i` contains a vector.
    mask: u8,
    /// Number of row slots appended to this chunk (`0..=VECTOR_CHUNK_SIZE`).
    len: usize,
}

impl VectorChunkBuilder {
    /// Create a builder for vectors of dimensionality `dim` encoded as `dtype`.
    pub fn new(dim: usize, dtype: VectorStorageDtype) -> Self {
        let stride = dtype.vec_bytes(dim);
        Self {
            dim,
            dtype,
            stride,
            buf: Vec::with_capacity(VECTOR_CHUNK_SIZE * stride + 1),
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

    #[inline]
    fn ensure_capacity(&mut self) {
        if self.buf.capacity() < VECTOR_CHUNK_SIZE * self.stride + 1 {
            self.buf
                .reserve(VECTOR_CHUNK_SIZE * self.stride + 1);
        }
    }

    /// Append a present vector, encoding it in the builder's storage dtype.
    #[inline]
    pub fn push_present(&mut self, vec: &[f32]) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        self.ensure_capacity();
        match self.dtype {
            VectorStorageDtype::F32 => {
                #[cfg(target_endian = "little")]
                self.buf.extend_from_slice(bytemuck::cast_slice(vec));
                #[cfg(not(target_endian = "little"))]
                {
                    for &v in vec {
                        self.buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            VectorStorageDtype::F16 => {
                for &v in vec {
                    self.buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
        }
        self.mask |= 1u8 << self.len;
        self.len += 1;
    }

    /// Append a present vector from little-endian raw `f32` bytes (`dim * 4` bytes),
    /// converting to the builder's storage dtype when needed.
    #[inline]
    pub fn push_present_f32_bytes(&mut self, vec_bytes: &[u8]) {
        debug_assert_eq!(vec_bytes.len(), self.dim * 4);
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        self.ensure_capacity();
        match self.dtype {
            VectorStorageDtype::F32 => self.buf.extend_from_slice(vec_bytes),
            VectorStorageDtype::F16 => {
                for chunk in vec_bytes.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    self.buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
        }
        self.mask |= 1u8 << self.len;
        self.len += 1;
    }

    /// Append a present vector from bytes already encoded in the builder's storage dtype.
    #[inline]
    pub fn push_present_storage_bytes(&mut self, vec_bytes: &[u8]) {
        debug_assert_eq!(vec_bytes.len(), self.stride);
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        self.ensure_capacity();
        self.buf.extend_from_slice(vec_bytes);
        self.mask |= 1u8 << self.len;
        self.len += 1;
    }

    /// Append an absent/tombstoned slot (zero-filled, presence bit left `0`).
    #[inline]
    pub fn push_absent(&mut self) {
        debug_assert!(self.len < VECTOR_CHUNK_SIZE);
        self.ensure_capacity();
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
        self.buf.push(self.mask);
        let out = std::mem::take(&mut self.buf);
        self.mask = 0;
        self.len = 0;
        Some(out)
    }
}

/// Zero-copy reader over a `cf_vector_chunks` value blob.
///
/// Validates the trailing 1-byte presence mask and chunk byte length once, then slices
/// individual slot vectors directly out of a RocksDB pinned slice without copying.
///
/// ```text
/// let view = VectorChunkView::parse(pinned_slice, dim, dtype)?;
/// if let Some(vec_bytes) = view.vector_bytes(slot) { ... }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct VectorChunkView<'a> {
    /// Raw chunk payload bytes (vector slots followed by the 1-byte presence mask).
    bytes: &'a [u8],
    /// Persisted element encoding of this chunk's vectors.
    dtype: VectorStorageDtype,
    /// Byte length of a single encoded vector (`dim * dtype.elem_bytes()`).
    stride: usize,
    /// Number of row slots encoded in this chunk (`1..=VECTOR_CHUNK_SIZE`).
    chunk_len: usize,
    /// Bit `i` is set iff slot `i` has a valid vector.
    mask: u8,
}

impl<'a> VectorChunkView<'a> {
    /// Parse and validate a `cf_vector_chunks` value blob for dimensionality `dim` and `dtype`.
    #[inline]
    pub fn parse(bytes: &'a [u8], dim: usize, dtype: VectorStorageDtype) -> Result<Self> {
        let stride = dim.checked_mul(dtype.elem_bytes()).unwrap_or(0);
        if stride == 0 || bytes.len() < 1 + stride {
            return Err(TreeError::CorruptedData(format!(
                "vector chunk too small ({} bytes) for dim {dim}",
                bytes.len()
            )));
        }
        let payload_len = bytes.len() - 1;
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
        let mask = bytes[payload_len];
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
            dtype,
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

    /// Persisted element encoding of this chunk's vectors.
    #[inline]
    pub fn dtype(&self) -> VectorStorageDtype {
        self.dtype
    }

    /// Bitmask of present vector slots (`bit i` corresponds to slot `i`).
    #[inline]
    pub fn mask(&self) -> u8 {
        self.mask
    }

    /// Return `true` if `slot` is within bounds and has a stored vector.
    #[inline]
    pub fn has_vector(&self, slot: usize) -> bool {
        slot < self.chunk_len && ((self.mask >> slot) & 1) != 0
    }

    /// Return the stored-dtype byte slice for `slot` if present.
    #[inline]
    pub fn vector_bytes(&self, slot: usize) -> Option<&'a [u8]> {
        if !self.has_vector(slot) {
            return None;
        }
        let off = slot * self.stride;
        Some(&self.bytes[off..off + self.stride])
    }

    /// Return a [`VectorBytes`] view for `slot` if present.
    #[inline]
    pub fn vector_view(&self, slot: usize) -> Option<VectorBytes<'a>> {
        self.vector_bytes(slot)
            .map(|bytes| VectorBytes::new(bytes, self.dtype))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::decode_vector_storage_slice;

    fn round_trip(dtype: VectorStorageDtype) {
        let dim = 4;
        let mut b = VectorChunkBuilder::new(dim, dtype);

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
        assert_eq!(blob.len(), 4 * dtype.vec_bytes(dim) + 1);
        let view = VectorChunkView::parse(&blob, dim, dtype).unwrap();
        assert_eq!(view.chunk_len(), 4);
        assert_eq!(view.mask(), 0b1010);
        assert_eq!(view.dtype(), dtype);
        assert!(!view.has_vector(0));
        assert!(view.has_vector(1));
        assert!(!view.has_vector(2));
        assert!(view.has_vector(3));
        assert!(!view.has_vector(4));
        assert_eq!(
            decode_vector_storage_slice(view.vector_bytes(1).unwrap(), dtype, dim).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            decode_vector_storage_slice(view.vector_bytes(3).unwrap(), dtype, dim).unwrap(),
            vec![5.0, 6.0, 7.0, 8.0]
        );
        let vb = view.vector_view(1).unwrap();
        assert_eq!(vb.dtype, dtype);
        assert_eq!(vb.decode_f32(dim).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        let d = vb
            .distance(DistanceMetric::L2Squared, &[0.0, 0.0, 0.0, 0.0], dim)
            .unwrap();
        assert!((d - 30.0).abs() < 0.05);

        // Full 8-slot chunk.
        for i in 0..VECTOR_CHUNK_SIZE {
            b.push_present(&[i as f32, 0.0, 0.0, 1.0]);
        }
        let full_blob = b.finish().expect("full chunk");
        let full_view = VectorChunkView::parse(&full_blob, dim, dtype).unwrap();
        assert_eq!(full_view.chunk_len(), VECTOR_CHUNK_SIZE);
        assert_eq!(full_view.mask(), 0xFF);
        let last = decode_vector_storage_slice(
            full_view.vector_bytes(VECTOR_CHUNK_SIZE - 1).unwrap(),
            dtype,
            dim,
        )
        .unwrap();
        assert_eq!(last, vec![(VECTOR_CHUNK_SIZE - 1) as f32, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn builder_and_view_round_trip_f32_and_f16() {
        round_trip(VectorStorageDtype::F32);
        round_trip(VectorStorageDtype::F16);
    }

    #[test]
    fn push_helpers_convert_f32_bytes_to_storage_dtype() {
        let dim = 4;
        let f32_bytes: Vec<u8> = [1.0f32, -2.0, 3.5, 0.25]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        for dtype in [VectorStorageDtype::F32, VectorStorageDtype::F16] {
            let mut b = VectorChunkBuilder::new(dim, dtype);
            b.push_present_f32_bytes(&f32_bytes);
            let blob = b.finish().unwrap();
            let view = VectorChunkView::parse(&blob, dim, dtype).unwrap();
            assert_eq!(
                view.vector_view(0).unwrap().decode_f32(dim).unwrap(),
                vec![1.0, -2.0, 3.5, 0.25]
            );
        }
        let mut b16 = VectorChunkBuilder::new(dim, VectorStorageDtype::F16);
        b16.push_present(&[1.0, -2.0, 3.5, 0.25]);
        let blob = b16.finish().unwrap();
        let mut b_copy = VectorChunkBuilder::new(dim, VectorStorageDtype::F16);
        b_copy.push_present_storage_bytes(&blob[..dim * 2]);
        let blob2 = b_copy.finish().unwrap();
        assert_eq!(&blob[..dim * 2], &blob2[..dim * 2]);
    }

    #[test]
    fn view_rejects_corrupt_blobs() {
        let dim = 4;
        let dtype = VectorStorageDtype::F32;
        let stride = dtype.vec_bytes(dim);
        assert!(VectorChunkView::parse(&[0u8; 1], dim, dtype).is_err());
        assert!(VectorChunkView::parse(&vec![0u8; stride], dim, dtype).is_err());
        // Too many slots (9 > VECTOR_CHUNK_SIZE).
        assert!(VectorChunkView::parse(&vec![0u8; 9 * stride + 1], dim, dtype).is_err());
        // Valid size for 2 slots, but zero mask.
        assert!(VectorChunkView::parse(&vec![0u8; 2 * stride + 1], dim, dtype).is_err());
        // Valid size for 2 slots, but out-of-range mask bit 2 set.
        let mut bad_mask = vec![0u8; 2 * stride + 1];
        *bad_mask.last_mut().unwrap() = 0b100;
        assert!(VectorChunkView::parse(&bad_mask, dim, dtype).is_err());
        // F16 blob parsed as F32 has wrong payload divisibility.
        let mut b = VectorChunkBuilder::new(dim, VectorStorageDtype::F16);
        b.push_present(&[1.0; 4]);
        let f16_blob = b.finish().unwrap();
        let view = VectorChunkView::parse(&f16_blob, dim, VectorStorageDtype::F16).unwrap();
        assert_eq!(view.chunk_len(), 1);
        assert!(VectorChunkView::parse(&f16_blob, dim, VectorStorageDtype::F32).is_err());
    }
}
