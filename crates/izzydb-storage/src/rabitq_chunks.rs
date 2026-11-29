//! Contiguous sealed-segment 4-bit rotated RaBitQ code chunk codec for `cf_rabitq_codes`.
//!
//! Each chunk packs up to [`RABITQ_CHUNK_SIZE`] (256) contiguous slot records
//! (`[res_norm_sq: f32 LE][vl: f32 LE][delta: f32 LE][nibbles: rabitq_words * 32 B]`),
//! followed by a 32-byte little-endian `[u64; 4]` presence bitmask. Absent slots store
//! `res_norm_sq = NaN` so flat resident segment slabs never need separate presence reads.

use izzydb_core::config::RABITQ_CHUNK_SIZE;
use izzydb_core::error::{Result, TreeError};

/// Trailing presence bitmask size in bytes (`[u64; 4]` covers 256 slots).
pub const RABITQ_MASK_BYTES: usize = 32;

/// Return the encoded byte length of one 4-bit slot in `cf_rabitq_codes` for `rabitq_words`
/// (`padded_dim / 64`, so `padded_dim / 2 = rabitq_words * 32`).
#[inline]
pub const fn rabitq_slot_stride(rabitq_words: usize) -> usize {
    12 + rabitq_words * 32
}

/// Incremental encoder for one `cf_rabitq_codes` value holding up to `RABITQ_CHUNK_SIZE` codes.
///
/// Used at segment seal, compaction, and bulk import to pack sealed segment 4-bit rotated
/// residual codes encoded against the collection's global routing reference centroid.
///
/// ```text
/// [slot 0: 12 + padded_dim/2 B] ... [slot len-1] [presence_mask: 4 * u64 LE]
///   slot = [res_norm_sq: f32 LE (NaN if absent)][vl: f32 LE][delta: f32 LE][nibbles: u8 * (padded_dim/2)]
/// ```
pub struct RabitqChunkBuilder {
    /// Number of packed nibble bytes per vector (`padded_dim / 2 = rabitq_words * 32`).
    nibble_bytes: usize,
    /// Byte length of one slot record (`12 + nibble_bytes`).
    stride: usize,
    /// Reusable staging buffer holding contiguous slot bytes.
    buf: Vec<u8>,
    /// 256-bit presence mask (`mask[slot >> 6]` bit `slot & 63` is `1` iff slot has a code).
    mask: [u64; 4],
    /// Number of row slots accumulated in this chunk (`0..=RABITQ_CHUNK_SIZE`).
    len: usize,
}

impl RabitqChunkBuilder {
    /// Create a builder for packed 4-bit RaBitQ chunks with `rabitq_words` (`padded_dim / 64`).
    pub fn new(rabitq_words: usize) -> Self {
        let nibble_bytes = rabitq_words * 32;
        let stride = 12 + nibble_bytes;
        Self {
            nibble_bytes,
            stride,
            buf: Vec::with_capacity(RABITQ_CHUNK_SIZE * stride + RABITQ_MASK_BYTES),
            mask: [0u64; 4],
            len: 0,
        }
    }

    /// Reset the builder for the next chunk, keeping its allocated buffer.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.mask = [0u64; 4];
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

    /// Append a present 4-bit RaBitQ code slot in little-endian wire order.
    #[inline]
    pub fn push_present(&mut self, res_norm_sq: f32, vl: f32, delta: f32, nibbles: &[u8]) {
        debug_assert!(!res_norm_sq.is_nan());
        debug_assert_eq!(nibbles.len(), self.nibble_bytes);
        debug_assert!(self.len < RABITQ_CHUNK_SIZE);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            self.buf
                .reserve(RABITQ_CHUNK_SIZE * self.stride + RABITQ_MASK_BYTES);
        }
        self.buf.extend_from_slice(&res_norm_sq.to_le_bytes());
        self.buf.extend_from_slice(&vl.to_le_bytes());
        self.buf.extend_from_slice(&delta.to_le_bytes());
        self.buf.extend_from_slice(nibbles);
        self.mask[self.len >> 6] |= 1u64 << (self.len & 63);
        self.len += 1;
    }

    /// Append an absent/vectorless slot (`res_norm_sq = NaN`, presence bit left `0`).
    #[inline]
    pub fn push_absent(&mut self) {
        debug_assert!(self.len < RABITQ_CHUNK_SIZE);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            self.buf
                .reserve(RABITQ_CHUNK_SIZE * self.stride + RABITQ_MASK_BYTES);
        }
        let start = self.buf.len();
        self.buf.extend_from_slice(&f32::NAN.to_le_bytes());
        self.buf.resize(start + self.stride, 0);
        self.len += 1;
    }

    /// Finalize and return the encoded chunk blob if at least one slot is present,
    /// then reset the builder for reuse.
    pub fn finish(&mut self) -> Option<Vec<u8>> {
        if self.len == 0 || self.nibble_bytes == 0 || self.mask == [0u64; 4] {
            self.clear();
            return None;
        }
        for w in self.mask {
            self.buf.extend_from_slice(&w.to_le_bytes());
        }
        let out = std::mem::take(&mut self.buf);
        self.mask = [0u64; 4];
        self.len = 0;
        Some(out)
    }
}

/// Zero-copy reader over a `cf_rabitq_codes` value blob.
///
/// Validates the trailing `[u64; 4]` presence mask and byte length once, then exposes both
/// individual slot records and the contiguous `[0..chunk_len * stride]` payload for slab caching.
///
/// ```text
/// let view = RabitqChunkView::parse(blob, rabitq_words)?;
/// if let Some(slot_bytes) = view.slot_bytes(slot) { ... }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct RabitqChunkView<'a> {
    /// Raw chunk payload bytes (slot records followed by 32-byte LE presence mask).
    bytes: &'a [u8],
    /// Byte stride of one slot record (`12 + rabitq_words * 32`).
    stride: usize,
    /// Number of row slots covered by this chunk (`1..=RABITQ_CHUNK_SIZE`).
    chunk_len: usize,
    /// 256-bit presence mask (`mask[slot >> 6]` bit `slot & 63`).
    mask: [u64; 4],
}

impl<'a> RabitqChunkView<'a> {
    /// Parse and validate a `cf_rabitq_codes` value blob for `rabitq_words` (`padded_dim / 64`).
    #[inline]
    pub fn parse(bytes: &'a [u8], rabitq_words: usize) -> Result<Self> {
        let stride = rabitq_slot_stride(rabitq_words);
        if rabitq_words == 0 || bytes.len() < RABITQ_MASK_BYTES + stride {
            return Err(TreeError::CorruptedData(format!(
                "rabitq chunk too small ({} bytes) for {rabitq_words} words",
                bytes.len()
            )));
        }
        let payload_len = bytes.len() - RABITQ_MASK_BYTES;
        if !payload_len.is_multiple_of(stride) {
            return Err(TreeError::CorruptedData(format!(
                "rabitq chunk payload {payload_len} not divisible by stride {stride}"
            )));
        }
        let chunk_len = payload_len / stride;
        if chunk_len == 0 || chunk_len > RABITQ_CHUNK_SIZE {
            return Err(TreeError::CorruptedData(format!(
                "rabitq chunk len {chunk_len} out of 1..={RABITQ_CHUNK_SIZE}"
            )));
        }
        let tail = &bytes[payload_len..];
        let mask = [
            u64::from_le_bytes(tail[0..8].try_into().unwrap()),
            u64::from_le_bytes(tail[8..16].try_into().unwrap()),
            u64::from_le_bytes(tail[16..24].try_into().unwrap()),
            u64::from_le_bytes(tail[24..32].try_into().unwrap()),
        ];
        if mask == [0u64; 4] {
            return Err(TreeError::CorruptedData(
                "rabitq chunk stored with empty presence mask".into(),
            ));
        }
        for (w_idx, &w) in mask.iter().enumerate() {
            let word_start = w_idx * 64;
            if chunk_len <= word_start {
                if w != 0 {
                    return Err(TreeError::CorruptedData(format!(
                        "rabitq chunk mask word {w_idx} non-zero past len {chunk_len}"
                    )));
                }
            } else {
                let valid = chunk_len - word_start;
                if valid < 64 && (w >> valid) != 0 {
                    return Err(TreeError::CorruptedData(format!(
                        "rabitq chunk mask word {w_idx} has out-of-range bits for len {chunk_len}"
                    )));
                }
            }
        }
        Ok(Self {
            bytes,
            stride,
            chunk_len,
            mask,
        })
    }

    /// Number of row slots covered by this chunk (`1..=RABITQ_CHUNK_SIZE`).
    #[inline]
    pub fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    /// Contiguous `[0..chunk_len * stride]` slot payload without trailing mask bytes.
    #[inline]
    pub fn payload_bytes(&self) -> &'a [u8] {
        &self.bytes[..self.chunk_len * self.stride]
    }

    /// 256-bit presence mask for slots `0..chunk_len`.
    #[inline]
    pub fn mask(&self) -> [u64; 4] {
        self.mask
    }

    /// Return `true` iff `slot < chunk_len` and has a present RaBitQ code.
    #[inline]
    pub fn is_present(&self, slot: usize) -> bool {
        slot < self.chunk_len && ((self.mask[slot >> 6] >> (slot & 63)) & 1 != 0)
    }

    /// Raw byte slice for `slot` if present, otherwise `None`.
    #[inline]
    pub fn slot_bytes(&self, slot: usize) -> Option<&'a [u8]> {
        if !self.is_present(slot) {
            return None;
        }
        let start = slot * self.stride;
        Some(&self.bytes[start..start + self.stride])
    }

    /// Decode scalar metadata `(res_norm_sq, vl, delta)` and nibble bytes for `slot`.
    #[inline]
    pub fn slot_parts(&self, slot: usize) -> Option<(f32, f32, f32, &'a [u8])> {
        let s = self.slot_bytes(slot)?;
        let res_norm_sq = f32::from_le_bytes(s[0..4].try_into().unwrap());
        let vl = f32::from_le_bytes(s[4..8].try_into().unwrap());
        let delta = f32::from_le_bytes(s[8..12].try_into().unwrap());
        Some((res_norm_sq, vl, delta, &s[12..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_view_round_trip_partial_and_full() {
        let words = 2;
        let nib_len = words * 32;
        let mut b = RabitqChunkBuilder::new(words);
        assert!(b.is_empty());
        assert_eq!(b.finish(), None);

        b.push_absent();
        assert_eq!(b.len(), 1);
        assert_eq!(b.finish(), None);

        let n0 = vec![0xA5u8; nib_len];
        let n2 = vec![0x3Cu8; nib_len];
        b.push_present(1.5, -0.5, 0.25, &n0);
        b.push_absent();
        b.push_present(3.0, -1.0, 0.75, &n2);
        let blob = b.finish().expect("non-empty chunk");
        assert!(b.is_empty());
        assert_eq!(blob.len(), 3 * rabitq_slot_stride(words) + RABITQ_MASK_BYTES);

        let view = RabitqChunkView::parse(&blob, words).unwrap();
        assert_eq!(view.chunk_len(), 3);
        assert!(view.is_present(0));
        assert!(!view.is_present(1));
        assert!(view.is_present(2));
        assert!(!view.is_present(3));

        let (rn0, vl0, d0, c0) = view.slot_parts(0).unwrap();
        assert_eq!((rn0, vl0, d0), (1.5, -0.5, 0.25));
        assert_eq!(c0, n0.as_slice());
        assert!(view.slot_bytes(1).is_none());
        let (rn2, vl2, d2, c2) = view.slot_parts(2).unwrap();
        assert_eq!((rn2, vl2, d2), (3.0, -1.0, 0.75));
        assert_eq!(c2, n2.as_slice());

        for i in 0..RABITQ_CHUNK_SIZE {
            let nibs = vec![i as u8; nib_len];
            b.push_present(i as f32, 0.0, 1.0, &nibs);
        }
        let full = b.finish().unwrap();
        let full_view = RabitqChunkView::parse(&full, words).unwrap();
        assert_eq!(full_view.chunk_len(), RABITQ_CHUNK_SIZE);
        assert_eq!(full_view.mask(), [u64::MAX; 4]);
    }

    #[test]
    fn view_rejects_corrupt_blobs() {
        let stride = rabitq_slot_stride(2);
        assert!(RabitqChunkView::parse(&[0u8; 32], 2).is_err());
        assert!(RabitqChunkView::parse(&vec![0u8; stride + 33], 2).is_err());
        assert!(RabitqChunkView::parse(&vec![0u8; stride + 32], 2).is_err());
        let mut bad_mask = vec![0u8; stride + 32];
        bad_mask[stride] = 0b10;
        assert!(RabitqChunkView::parse(&bad_mask, 2).is_err());
    }
}
