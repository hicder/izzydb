//! Zero-copy leaf node view.

use std::borrow::Cow;
use izzydb_core::config::{NodeId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_rabitq::FastscanRowIds;

use super::*;

/// Alias for the Fastscan row-id resolver returned by [`LeafNodeView::row_ids`].
pub type LeafRowIdView<'a> = FastscanRowIds<'a>;

/// Zero-copy borrowed view over serialized [`PackedLeafNode`] bytes (e.g. from `DBPinnableSlice`).
///
/// Parses the compact v5 Fastscan layout (`LEAF_FORMAT_VERSION = 5`): compact
/// segment-run or raw `row_ids`, transposed nibble codes, `f16`/`f32` factors and
/// centroids, and optional inline 2-bit `ex_codes` + `ex_scales`.
///
/// ```text
/// let view = LeafNodeView::parse(slice, dim, padded_dim, rabitq_words)?;
/// let row = view.row_id(0);
/// let factor32 = view.factors_f32();
/// for slot in 0..view.slot_cap {
///     let _ = view.is_live(slot);
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LeafNodeView<'a> {
    /// Parent node id (`None` for the root leaf).
    pub parent_id: Option<NodeId>,
    /// Number of addressable leaf slots (`slot_cap`).
    pub slot_cap: usize,
    /// Number of live slots in this leaf.
    pub live_count: usize,
    /// Hint tracking pending tombstoned/stale slots.
    pub stale_hint: u32,
    /// On-disk leaf format version (always `LEAF_FORMAT_VERSION`).
    pub format_version: u8,
    /// Leaf header flags (`LEAF_FLAG_*`).
    pub flags: u8,
    /// `slot_cap.next_multiple_of(8)` — padding for the SoA factor arrays.
    pub padded_slots: usize,
    /// Padded dimension used by the transposed codes.
    pub padded_dim: usize,
    /// Live-slot bitmask bytes (one bit per slot).
    pub live_mask_bytes: &'a [u8],
    /// Transposed nibble codes: `ceil(slot_cap/32) * (padded_dim/4) * 16` bytes.
    pub codes_bytes: &'a [u8],
    /// Per-slot squared residual norms (`f16` or `f32` LE, padded to `padded_slots`).
    pub res_norm_sqs_bytes: &'a [u8],
    /// Per-slot 1-bit scales (`f16` or `f32` LE, padded to `padded_slots`).
    pub scales_bytes: &'a [u8],
    /// Stored per-slot RaBitQ error factors (`f16` or `f32` LE, padded to `padded_slots`).
    pub f_errors_bytes: &'a [u8],
    /// Leaf centroid (`f16` or `f32` LE, `dim` components).
    pub centroid_bytes: &'a [u8],
    /// Pre-rotated leaf centroid (`f16` or `f32` LE, `padded_dim` components).
    pub rotated_centroid_bytes: &'a [u8],
    /// Optional 2-bit extension codes, slot-major `[padded_slots][rabitq_words]` `u64 LE`;
    /// empty unless `has_ex_codes()`.
    pub ex_codes_bytes: &'a [u8],
    /// Optional 2-bit extension scales (`f16` or `f32` LE, padded to `padded_slots`);
    /// empty unless `has_ex_codes()`.
    pub ex_scales_bytes: &'a [u8],
    /// Encoded colocated scalar attribute block (empty when the leaf has no eligible attrs).
    pub attr_bytes: &'a [u8],
    /// Raw or segment-run row-id resolver (`row_id(slot)` resolves ids on demand).
    row_ids: FastscanRowIds<'a>,
}

impl<'a> LeafNodeView<'a> {
    pub fn parse(
        bytes: &'a [u8],
        dim: usize,
        padded_dim: usize,
        rabitq_words: usize,
    ) -> Result<Self> {
        if bytes.len() < LEAF_HEADER_LEN {
            return Err(TreeError::CorruptedData(format!(
                "PackedLeafNode header too short: {}",
                bytes.len()
            )));
        }
        if padded_dim == 0 || !padded_dim.is_multiple_of(4) {
            return Err(TreeError::CorruptedData(format!(
                "invalid padded_dim {padded_dim} for PackedLeafNode"
            )));
        }
        let parent_id = decode_parent_flag(bytes[0], &bytes[8..12])?;
        let flags = bytes[1];
        const KNOWN_FLAGS: u8 = LEAF_FLAG_ROW_IDS_RAW
            | LEAF_FLAG_FACTORS_F32
            | LEAF_FLAG_HAS_EX_CODES
            | LEAF_FLAG_CENTROIDS_F32;
        if flags & !KNOWN_FLAGS != 0 {
            return Err(TreeError::CorruptedData(format!(
                "PackedLeafNode has unknown header flags {flags:#x}"
            )));
        }
        let mask_words = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let slot_cap = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let live_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let stale_hint = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let format_version = bytes[20];
        if format_version != LEAF_FORMAT_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported PackedLeafNode format version {format_version} (expected {LEAF_FORMAT_VERSION}); recreate the collection"
            )));
        }
        let attr_len = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], 0]) as usize;
        if mask_words != slot_cap.div_ceil(64) || live_count > slot_cap {
            return Err(TreeError::CorruptedData(format!(
                "invalid PackedLeafNode header: slot_cap={slot_cap}, live_count={live_count}, mask_words={mask_words}"
            )));
        }

        let row_ids_raw = flags & LEAF_FLAG_ROW_IDS_RAW != 0;
        let factors_f32 = flags & LEAF_FLAG_FACTORS_F32 != 0;
        let has_ex_codes = flags & LEAF_FLAG_HAS_EX_CODES != 0;
        let centroids_f32 = flags & LEAF_FLAG_CENTROIDS_F32 != 0;

        let padded_slots = slot_cap.next_multiple_of(8);
        let factor_elem = if factors_f32 { 4 } else { 2 };
        let factors_len = padded_slots * factor_elem;
        let centroid_elem = if centroids_f32 { 4 } else { 2 };
        let centroid_len = dim * centroid_elem;
        let rotated_len = padded_dim * centroid_elem;
        let blocks = slot_cap.div_ceil(32);
        let groups = padded_dim / 4;
        let codes_len = blocks * groups * 16;
        let ex_codes_len = if has_ex_codes {
            padded_slots * rabitq_words * 8
        } else {
            0
        };
        let ex_scales_len = if has_ex_codes { factors_len } else { 0 };

        let mask_bytes_len = mask_words * 8;
        let mut off = LEAF_HEADER_LEN;
        let mask_end = off
            .checked_add(mask_bytes_len)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| {
                TreeError::CorruptedData("PackedLeafNode truncated live mask".into())
            })?;
        let live_mask_bytes = &bytes[off..mask_end];
        off = mask_end;

        let (row_ids, row_section_len) = if row_ids_raw {
            let row_len = padded_slots * 8;
            let end = off
                .checked_add(row_len)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| {
                    TreeError::CorruptedData("PackedLeafNode truncated raw row_ids".into())
                })?;
            let row_ids = FastscanRowIds::RawU64(&bytes[off..end]);
            (row_ids, row_len)
        } else {
            if padded_slots == 0 {
                return Err(TreeError::CorruptedData(
                    "PackedLeafNode compact row_ids with zero slots".into(),
                ));
            }
            if off + 2 > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "PackedLeafNode truncated compact row_ids".into(),
                ));
            }
            let num_runs = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
            let runs_len = 2 + num_runs * 6;
            if off + runs_len > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "PackedLeafNode truncated compact runs".into(),
                ));
            }
            let mut total = 0usize;
            for i in 0..num_runs {
                let base = off + 2 + i * 6;
                let count =
                    u16::from_le_bytes([bytes[base + 4], bytes[base + 5]]) as usize;
                total = total.checked_add(count).ok_or_else(|| {
                    TreeError::CorruptedData("PackedLeafNode run count overflow".into())
                })?;
            }
            if total != padded_slots {
                return Err(TreeError::CorruptedData(format!(
                    "PackedLeafNode compact runs cover {total} slots, expected {padded_slots}"
                )));
            }
            let locals_len = padded_slots * 2;
            let row_len = runs_len + locals_len;
            let end = off
                .checked_add(row_len)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| {
                    TreeError::CorruptedData(
                        "PackedLeafNode truncated compact locals".into(),
                    )
                })?;
            let row_ids = FastscanRowIds::CompactRuns {
                runs_bytes: &bytes[off..off + runs_len],
                locals_bytes: &bytes[off + runs_len..end],
            };
            (row_ids, row_len)
        };
        off += row_section_len;

        let expected_without_attr = off
            .checked_add(codes_len)
            .and_then(|v| v.checked_add(3 * factors_len))
            .and_then(|v| v.checked_add(centroid_len))
            .and_then(|v| v.checked_add(rotated_len))
            .and_then(|v| v.checked_add(ex_codes_len))
            .and_then(|v| v.checked_add(ex_scales_len))
            .ok_or_else(|| TreeError::CorruptedData("PackedLeafNode size overflow".into()))?;
        let expected = expected_without_attr
            .checked_add(attr_len)
            .ok_or_else(|| TreeError::CorruptedData("PackedLeafNode attr size overflow".into()))?;
        if bytes.len() != expected {
            return Err(TreeError::CorruptedData(format!(
                "PackedLeafNode expected {expected} bytes, got {}",
                bytes.len()
            )));
        }

        let codes_bytes = &bytes[off..off + codes_len];
        off += codes_len;
        let res_norm_sqs_bytes = &bytes[off..off + factors_len];
        off += factors_len;
        let scales_bytes = &bytes[off..off + factors_len];
        off += factors_len;
        let f_errors_bytes = &bytes[off..off + factors_len];
        off += factors_len;
        let centroid_bytes = &bytes[off..off + centroid_len];
        off += centroid_len;
        let rotated_centroid_bytes = &bytes[off..off + rotated_len];
        off += rotated_len;
        let ex_codes_bytes = &bytes[off..off + ex_codes_len];
        off += ex_codes_len;
        let ex_scales_bytes = &bytes[off..off + ex_scales_len];
        off += ex_scales_len;
        let attr_bytes = &bytes[off..off + attr_len];

        Ok(Self {
            parent_id,
            slot_cap,
            live_count,
            stale_hint,
            format_version,
            flags,
            padded_slots,
            padded_dim,
            live_mask_bytes,
            codes_bytes,
            res_norm_sqs_bytes,
            scales_bytes,
            f_errors_bytes,
            centroid_bytes,
            rotated_centroid_bytes,
            ex_codes_bytes,
            ex_scales_bytes,
            attr_bytes,
            row_ids,
        })
    }

    /// Header flags byte (`LEAF_FLAG_*` bits).
    #[inline]
    pub fn flags(&self) -> u8 {
        self.flags
    }

    /// `true` when per-slot factors are stored as `f32` instead of `f16`.
    #[inline]
    pub fn factors_f32(&self) -> bool {
        self.flags & LEAF_FLAG_FACTORS_F32 != 0
    }

    /// `true` when centroids are stored as `f32` instead of `f16`.
    #[inline]
    pub fn centroids_f32(&self) -> bool {
        self.flags & LEAF_FLAG_CENTROIDS_F32 != 0
    }

    /// `true` when the leaf carries inline 2-bit extended RaBitQ `ex_codes` + `ex_scales`.
    #[inline]
    pub fn has_ex_codes(&self) -> bool {
        self.flags & LEAF_FLAG_HAS_EX_CODES != 0
    }

    /// Row-id resolver (`RawU64` or `CompactRuns`) for this leaf.
    #[inline]
    pub fn row_ids(&self) -> LeafRowIdView<'a> {
        self.row_ids
    }

    /// Decode the centroid into `f32`, resizing `dst` to `dim`.
    pub fn centroid_f32_into(&self, dim: usize, dst: &mut Vec<f32>) -> Result<()> {
        dst.resize(dim, 0.0);
        if self.centroids_f32() {
            decode_f32_into(self.centroid_bytes, dst)
        } else {
            decode_f16_into(self.centroid_bytes, dst)
        }
    }

    /// Decode the rotated centroid into `f32`, resizing `dst` to `padded_dim`.
    pub fn rotated_centroid_f32_into(
        &self,
        padded_dim: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        dst.resize(padded_dim, 0.0);
        if self.centroids_f32() {
            decode_f32_into(self.rotated_centroid_bytes, dst)
        } else {
            decode_f16_into(self.rotated_centroid_bytes, dst)
        }
    }

    /// Read the stored squared residual norm for `slot` (decoding `f16` when needed).
    #[inline]
    pub fn res_norm_sq(&self, slot: usize) -> f32 {
        read_leaf_factor(self.res_norm_sqs_bytes, self.factors_f32(), slot)
    }

    /// Read the stored 1-bit scale factor for `slot`.
    #[inline]
    pub fn scale(&self, slot: usize) -> f32 {
        read_leaf_factor(self.scales_bytes, self.factors_f32(), slot)
    }

    /// Read the stored 1-bit error factor for `slot`.
    #[inline]
    pub fn f_error(&self, slot: usize) -> f32 {
        read_leaf_factor(self.f_errors_bytes, self.factors_f32(), slot)
    }

    /// Read the stored 2-bit extension scale for `slot` (0 when absent).
    #[inline]
    pub fn ex_scale(&self, slot: usize) -> f32 {
        if self.has_ex_codes() {
            read_leaf_factor(self.ex_scales_bytes, self.factors_f32(), slot)
        } else {
            0.0
        }
    }

    /// Extract the 1-bit `c_1` code words of `slot` from the transposed `codes_bytes`
    /// into `out` (`padded_dim / 64` words), overwriting every word.
    #[inline]
    pub fn slot_code_words_into(&self, slot: usize, out: &mut [u64]) {
        let words = self.padded_dim / 64;
        debug_assert_eq!(out.len(), words);
        let groups = self.padded_dim / 4;
        let block = slot / 32;
        let lane = slot % 32;
        let byte_in_block = (lane / 2) & 15;
        let base = block * groups * 16;
        let block_bytes = &self.codes_bytes[base..base + groups * 16];
        if lane & 1 == 0 {
            for (dst, chunk) in out
                .iter_mut()
                .zip(block_bytes.as_chunks::<256>().0)
            {
                let mut word = 0u64;
                for g in 0..16 {
                    let nib = chunk[g * 16 + byte_in_block] & 0x0F;
                    word |= (nib as u64) << (g * 4);
                }
                *dst = word;
            }
        } else {
            for (dst, chunk) in out
                .iter_mut()
                .zip(block_bytes.as_chunks::<256>().0)
            {
                let mut word = 0u64;
                for g in 0..16 {
                    let nib = chunk[g * 16 + byte_in_block] >> 4;
                    word |= (nib as u64) << (g * 4);
                }
                *dst = word;
            }
        }
    }

    /// Extract the inline 2-bit `c_ex` code words of `slot` into `out`
    /// (`rabitq_words` words), overwriting every word; all zeros when absent.
    #[inline]
    pub fn ex_code_words_into(&self, slot: usize, rabitq_words: usize, out: &mut [u64]) {
        debug_assert_eq!(out.len(), rabitq_words);
        if !self.has_ex_codes() {
            out.fill(0);
            return;
        }
        let base = slot * rabitq_words * 8;
        let src = &self.ex_codes_bytes[base..base + rabitq_words * 8];
        for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<8>().0) {
            *dst = u64::from_le_bytes(*chunk);
        }
    }

    #[inline]
    pub fn has_tombstones(&self) -> bool {
        self.live_count < self.slot_cap
    }

    #[inline]
    pub fn mask_word_count(&self) -> usize {
        self.live_mask_bytes.len() / 8
    }

    #[inline]
    pub fn copy_live_mask_into(&self, dst: &mut Vec<u64>) {
        let words = self.mask_word_count();
        dst.clear();
        dst.reserve(words);
        for &chunk in self.live_mask_bytes.as_chunks::<8>().0 {
            dst.push(u64::from_le_bytes(chunk));
        }
    }

    #[inline]
    pub fn and_live_mask_into(&self, words_buf: &mut [u64]) {
        for (dst, &chunk) in words_buf
            .iter_mut()
            .zip(self.live_mask_bytes.as_chunks::<8>().0)
        {
            *dst &= u64::from_le_bytes(chunk);
        }
    }

    #[inline]
    pub fn is_live(&self, slot: usize) -> bool {
        if slot >= self.slot_cap {
            return false;
        }
        let w = slot >> 6;
        let word = u64::from_le_bytes(
            self.live_mask_bytes[w * 8..(w + 1) * 8]
                .try_into()
                .unwrap(),
        );
        ((word >> (slot & 63)) & 1) != 0
    }

    #[inline]
    pub fn row_id(&self, slot: usize) -> RowId {
        RowId(self.row_ids.get(slot))
    }

    pub fn centroid_cow(&self, dim: usize) -> Result<Cow<'a, [f32]>> {
        if self.centroids_f32() {
            borrow_f32_slice(self.centroid_bytes, dim)
        } else {
            Ok(Cow::Owned(decode_f16_slice(self.centroid_bytes, dim)?))
        }
    }
}

#[inline]
pub(super) fn decode_parent_flag(flag: u8, pid_bytes: &[u8]) -> Result<Option<NodeId>> {
    let raw = u32::from_le_bytes(pid_bytes.try_into().unwrap());
    match flag {
        0 => Ok(None),
        1 => Ok(Some(raw)),
        other => Err(TreeError::CorruptedData(format!(
            "invalid has_parent flag: {other}"
        ))),
    }
}
