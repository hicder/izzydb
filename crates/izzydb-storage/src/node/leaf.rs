//! Packed leaf ANN nodes.

use izzydb_core::config::{LocalId, NodeId, RowId};
use izzydb_core::error::Result;
use izzydb_core::simd::{f32_to_f16_bits, f32_to_f16_bits_ceil};
use izzydb_rabitq::{EncodeScratch, QuantizedEntry, RabitqQuantizer, error_factor_from_factors};

use super::*;

/// Packed slot-indexed leaf node (`slot` is leaf-local) stored in `cf_leaf_entries`.
///
/// Arrays (`row_ids`, `res_norm_sqs`, `scales`, `codes`, optional `ex_codes`/`ex_scales`)
/// are padded to `slot_cap.next_multiple_of(8)` so 8-wide RaBitQ SIMD loops execute cleanly
/// over 64-byte tiles: `codes[((slot / 8) * rabitq_words + w) * 8 + (slot % 8)]`.
/// [`PackedLeafNode::encode`] transposes the codes into the compact Fastscan v5 layout
/// with segment-run/raw `row_ids`, `f16` (or `f32` fallback) factors/centroids, and
/// optional inline 2-bit extended RaBitQ codes; [`PackedLeafNode::decode`] reconstructs
/// the in-memory tiled representation.
///
/// ```text
/// let mut leaf = PackedLeafNode::empty(None, dim, padded_dim);
/// leaf.reset_and_encode(&row_ids, &flat_vectors, &quantizer, dim, &mut scratch, 1);
/// let bytes = leaf.encode(dim, padded_dim, quantizer.num_words());
/// let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, quantizer.num_words())?;
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PackedLeafNode {
    /// Parent node id (`None` when this leaf is the tree root).
    pub parent_id: Option<NodeId>,
    /// Number of addressable leaf slots.
    pub slot_cap: usize,
    /// Number of live slots.
    pub live_count: usize,
    /// Hint tracking pending tombstoned/stale slots.
    pub stale_hint: u32,
    /// Live-slot bitmask words.
    pub live_mask: Vec<u64>,
    /// Full-precision `f32` leaf centroid (`dim` components).
    pub centroid: Vec<f32>,
    /// Pre-rotated leaf centroid (`padded_dim` components).
    pub rotated_centroid: Vec<f32>,
    /// Raw `RowId` values padded to `slot_cap.next_multiple_of(8)`.
    pub row_ids: Vec<u64>,
    /// Squared residual norms per padded slot.
    pub res_norm_sqs: Vec<f32>,
    /// 1-bit RaBitQ scales per padded slot.
    pub scales: Vec<f32>,
    /// 8-wide tiled 1-bit RaBitQ code words (`padded_slots * rabitq_words`).
    pub codes: Vec<u64>,
    /// Optional inline 2-bit extension code words, slot-major
    /// `[padded_slots][rabitq_words]`; empty for 1-bit leaves.
    pub ex_codes: Vec<u64>,
    /// Optional inline 2-bit extension scales per padded slot; empty for 1-bit leaves.
    pub ex_scales: Vec<f32>,
    /// Encoded [`LeafAttrBlock`](crate::leaf_attrs::LeafAttrBlock) slot-aligned inline scalars.
    pub attr_block: Vec<u8>,
}

impl PackedLeafNode {
    /// Construct a dense, encoded [`PackedLeafNode`] directly from `(centroid, row_ids, flat_vectors)`
    /// without a `TxContext`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_entries(
        parent_id: Option<NodeId>,
        centroid: Vec<f32>,
        row_ids: &[RowId],
        flat_vectors: &[f32],
        quantizer: &RabitqQuantizer,
        dim: usize,
        scratch: &mut EncodeScratch,
        rabitq_bits: u8,
    ) -> Self {
        let padded_dim = quantizer.padded_dim();
        let mut leaf = Self::empty(parent_id, dim, padded_dim);
        leaf.centroid = centroid;
        if row_ids.is_empty() {
            quantizer.rotate_into(&leaf.centroid, &mut leaf.rotated_centroid);
        } else {
            leaf.reset_and_encode(
                row_ids,
                flat_vectors,
                quantizer,
                dim,
                scratch,
                rabitq_bits,
            );
        }
        leaf
    }

    pub fn empty(parent_id: Option<NodeId>, dim: usize, padded_dim: usize) -> Self {
        Self {
            parent_id,
            slot_cap: 0,
            live_count: 0,
            stale_hint: 0,
            live_mask: Vec::new(),
            centroid: vec![0.0; dim],
            rotated_centroid: vec![0.0; padded_dim],
            row_ids: Vec::new(),
            res_norm_sqs: Vec::new(),
            scales: Vec::new(),
            codes: Vec::new(),
            ex_codes: Vec::new(),
            ex_scales: Vec::new(),
            attr_block: Vec::new(),
        }
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_live(&self, slot: usize) -> bool {
        slot < self.slot_cap && ((self.live_mask[slot >> 6] >> (slot & 63)) & 1) != 0
    }

    #[inline]
    pub fn row_id(&self, slot: usize) -> RowId {
        RowId(self.row_ids[slot])
    }

    /// Collect all live `RowId`s in slot order.
    pub fn live_row_ids(&self) -> Vec<RowId> {
        let mut out = Vec::with_capacity(self.live_count);
        for (w_idx, &word) in self.live_mask.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let bit = b.trailing_zeros() as usize;
                b &= b - 1;
                let slot = (w_idx << 6) | bit;
                if slot < self.slot_cap {
                    out.push(RowId(self.row_ids[slot]));
                }
            }
        }
        out
    }

    /// Collect all `(slot as LocalId, RowId)` pairs in ascending slot order.
    pub fn live_slot_row_pairs(&self) -> Vec<(LocalId, RowId)> {
        let mut out = Vec::with_capacity(self.live_count);
        for (w_idx, &word) in self.live_mask.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let bit = b.trailing_zeros() as usize;
                b &= b - 1;
                let slot = (w_idx << 6) | bit;
                if slot < self.slot_cap {
                    out.push((slot as LocalId, RowId(self.row_ids[slot])));
                }
            }
        }
        out
    }

    pub fn find_slot(&self, row_id: RowId) -> Option<usize> {
        let raw = row_id.raw();
        for (w_idx, &word) in self.live_mask.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let bit = b.trailing_zeros() as usize;
                b &= b - 1;
                let slot = (w_idx << 6) | bit;
                if slot < self.slot_cap && self.row_ids[slot] == raw {
                    return Some(slot);
                }
            }
        }
        None
    }

    pub(super) fn ensure_slot_storage(
        &mut self,
        new_slot_cap: usize,
        rabitq_bits: u8,
        rabitq_words: usize,
    ) {
        self.slot_cap = new_slot_cap;
        let padded = new_slot_cap.next_multiple_of(8);
        let mask_words = new_slot_cap.div_ceil(64);
        self.live_mask.resize(mask_words, 0);
        self.row_ids.resize(padded, 0);
        self.res_norm_sqs.resize(padded, 0.0);
        self.scales.resize(padded, 0.0);
        self.codes.resize(padded * rabitq_words, 0);
        if rabitq_bits >= 2 {
            self.ex_codes.resize(padded * rabitq_words, 0);
            self.ex_scales.resize(padded, 0.0);
        } else {
            self.ex_codes.clear();
            self.ex_scales.clear();
        }
    }

    pub(super) fn alloc_slot(&mut self, rabitq_bits: u8, rabitq_words: usize) -> usize {
        if self.live_count < self.slot_cap {
            for (w_idx, &word) in self.live_mask.iter().enumerate() {
                let inv = !word;
                if inv != 0 {
                    let bit = inv.trailing_zeros() as usize;
                    let slot = (w_idx << 6) | bit;
                    if slot < self.slot_cap {
                        return slot;
                    }
                }
            }
        }
        let slot = self.slot_cap;
        self.ensure_slot_storage(slot + 1, rabitq_bits, rabitq_words);
        slot
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_slot_code(
        &mut self,
        slot: usize,
        code: &[u64],
        ex_code: Option<&[u64]>,
        ex_scale: f32,
        rabitq_bits: u8,
        rabitq_words: usize,
    ) {
        let tile = slot >> 3;
        let lane = slot & 7;
        for (w, &word) in code.iter().enumerate() {
            self.codes[(tile * rabitq_words + w) * 8 + lane] = word;
        }
        if rabitq_bits >= 2 {
            let base = slot * rabitq_words;
            match ex_code {
                Some(ec) => {
                    debug_assert_eq!(ec.len(), rabitq_words);
                    self.ex_codes[base..base + rabitq_words].copy_from_slice(ec);
                    self.ex_scales[slot] = ex_scale;
                }
                None => {
                    for w in 0..rabitq_words {
                        self.ex_codes[base + w] = 0;
                    }
                    self.ex_scales[slot] = 0.0;
                }
            }
        }
    }

    /// Insert or update `row_id` at `known_slot` (or allocate/find a slot).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_entry(
        &mut self,
        row_id: RowId,
        known_slot: Option<LocalId>,
        res_norm_sq: f32,
        scale: f32,
        code: &[u64],
        ex_code: Option<&[u64]>,
        ex_scale: f32,
        rabitq_bits: u8,
        rabitq_words: usize,
    ) -> LocalId {
        debug_assert_eq!(code.len(), rabitq_words);
        let raw = row_id.raw();
        let existing_slot = known_slot
            .map(|s| s as usize)
            .filter(|&s| self.is_live(s) && self.row_ids[s] == raw)
            .or_else(|| self.find_slot(row_id));

        let slot = match existing_slot {
            Some(s) => s,
            None => {
                let s = self.alloc_slot(rabitq_bits, rabitq_words);
                self.live_mask[s >> 6] |= 1u64 << (s & 63);
                self.live_count += 1;
                self.row_ids[s] = raw;
                s
            }
        };
        self.res_norm_sqs[slot] = res_norm_sq;
        self.scales[slot] = scale;
        self.write_slot_code(
            slot,
            code,
            ex_code,
            ex_scale,
            rabitq_bits,
            rabitq_words,
        );
        self.attr_block.clear();
        slot as LocalId
    }

    /// Allocate/find slot for `row_id` with zeroed quantized fields (used before `re_encode_existing`).
    pub fn insert_slot_for_reencode(
        &mut self,
        row_id: RowId,
        rabitq_bits: u8,
        rabitq_words: usize,
    ) -> LocalId {
        if let Some(s) = self.find_slot(row_id) {
            return s as LocalId;
        }
        let s = self.alloc_slot(rabitq_bits, rabitq_words);
        self.live_mask[s >> 6] |= 1u64 << (s & 63);
        self.live_count += 1;
        self.row_ids[s] = row_id.raw();
        self.attr_block.clear();
        s as LocalId
    }

    /// Remove `row_id` (optionally at `known_slot`) while keeping all surviving entries' slots untouched.
    pub fn remove_entry(
        &mut self,
        row_id: RowId,
        known_slot: Option<LocalId>,
        rabitq_bits: u8,
        rabitq_words: usize,
    ) -> Option<LocalId> {
        let raw = row_id.raw();
        let slot = known_slot
            .map(|s| s as usize)
            .filter(|&s| self.is_live(s) && self.row_ids[s] == raw)
            .or_else(|| self.find_slot(row_id))?;

        self.remove_slot(slot, rabitq_bits, rabitq_words);
        Some(slot as LocalId)
    }

    /// Remove a slot directly (used when pruning stale entries by slot index).
    pub fn remove_slot(&mut self, slot: usize, rabitq_bits: u8, rabitq_words: usize) {
        if !self.is_live(slot) {
            return;
        }
        self.live_mask[slot >> 6] &= !(1u64 << (slot & 63));
        self.live_count -= 1;
        self.attr_block.clear();
        self.row_ids[slot] = 0;
        self.res_norm_sqs[slot] = 0.0;
        self.scales[slot] = 0.0;
        let tile = slot >> 3;
        let lane = slot & 7;
        for w in 0..rabitq_words {
            self.codes[(tile * rabitq_words + w) * 8 + lane] = 0;
        }
        if rabitq_bits >= 2 && !self.ex_codes.is_empty() {
            let base = slot * rabitq_words;
            for w in 0..rabitq_words {
                self.ex_codes[base + w] = 0;
            }
            self.ex_scales[slot] = 0.0;
        }

        let mut new_cap = self.slot_cap;
        while new_cap > 0 && !self.is_live(new_cap - 1) {
            new_cap -= 1;
        }
        if new_cap != self.slot_cap {
            self.ensure_slot_storage(new_cap, rabitq_bits, rabitq_words);
        }
    }

    /// Re-encode all live entries from `flat_vectors` (aligned with `self.live_slot_row_pairs()`)
    /// relative to `self.centroid` without altering any slot.
    pub fn re_encode_existing(
        &mut self,
        flat_vectors: &[f32],
        quantizer: &RabitqQuantizer,
        dim: usize,
        scratch: &mut EncodeScratch,
        rabitq_bits: u8,
    ) {
        debug_assert_eq!(self.centroid.len(), dim);
        let words = quantizer.num_words();
        self.ensure_slot_storage(self.slot_cap, rabitq_bits, words);
        quantizer.rotate_into(&self.centroid, &mut self.rotated_centroid);

        let live_slots = self.live_slot_row_pairs();
        assert_eq!(flat_vectors.len(), live_slots.len() * dim);

        let mut code_buf = vec![0u64; words];
        let mut ex_buf = vec![0u64; words];
        for ((slot, _), vec) in live_slots.into_iter().zip(flat_vectors.chunks_exact(dim)) {
            let s = slot as usize;
            if rabitq_bits >= 2 {
                let (res_norm_sq, scale, ex_scale) = quantizer.encode_2bit_into(
                    vec,
                    &self.centroid,
                    scratch,
                    &mut code_buf,
                    &mut ex_buf,
                );
                self.res_norm_sqs[s] = res_norm_sq;
                self.scales[s] = scale;
                self.write_slot_code(s, &code_buf, Some(&ex_buf), ex_scale, 2, words);
            } else {
                let (res_norm_sq, scale) = quantizer.encode_into(
                    vec,
                    &self.centroid,
                    scratch,
                    &mut code_buf,
                );
                self.res_norm_sqs[s] = res_norm_sq;
                self.scales[s] = scale;
                self.write_slot_code(s, &code_buf, None, 0.0, 1, words);
            }
        }
    }

    /// Compact entries into dense slots `0..n` and encode from `flat_vectors`.
    pub fn reset_and_encode(
        &mut self,
        row_ids: &[RowId],
        flat_vectors: &[f32],
        quantizer: &RabitqQuantizer,
        dim: usize,
        scratch: &mut EncodeScratch,
        rabitq_bits: u8,
    ) {
        let n = row_ids.len();
        let words = quantizer.num_words();
        self.live_mask.clear();
        self.row_ids.clear();
        self.res_norm_sqs.clear();
        self.scales.clear();
        self.codes.clear();
        self.ex_codes.clear();
        self.ex_scales.clear();

        self.live_count = n;
        self.stale_hint = 0;
        self.attr_block.clear();
        self.ensure_slot_storage(n, rabitq_bits, words);
        for (i, &rid) in row_ids.iter().enumerate() {
            self.live_mask[i >> 6] |= 1u64 << (i & 63);
            self.row_ids[i] = rid.raw();
        }
        self.re_encode_existing(flat_vectors, quantizer, dim, scratch, rabitq_bits);
    }

    pub fn entry_code_word(&self, slot: usize, word: usize, rabitq_words: usize) -> u64 {
        let tile = slot >> 3;
        let lane = slot & 7;
        self.codes[(tile * rabitq_words + word) * 8 + lane]
    }

    /// Return one inline 2-bit extension word for `slot` (0 when 1-bit / absent).
    pub fn entry_ex_code_word(&self, slot: usize, word: usize, rabitq_words: usize) -> u64 {
        if self.ex_codes.is_empty() {
            0
        } else {
            self.ex_codes[slot * rabitq_words + word]
        }
    }

    /// Serialize as compact leaf format v5 (Fastscan):
    ///
    /// ```text
    /// header(24, version=5) | live_mask | row_ids (compact runs or raw u64)
    /// | transposed codes: per 32-slot block, per 4-dim subquantizer, 16 bytes
    /// | res_norm_sqs | scales | f_errors  (f16 unless LEAF_FLAG_FACTORS_F32)
    /// | centroid | rotated_centroid      (f16 unless LEAF_FLAG_CENTROIDS_F32)
    /// | [ex_codes | ex_scales]           (only with LEAF_FLAG_HAS_EX_CODES)
    /// | attr_block
    /// ```
    pub fn encode(&self, dim: usize, padded_dim: usize, rabitq_words: usize) -> Vec<u8> {
        let padded_slots = self.slot_cap.next_multiple_of(8);
        let mask_words = self.slot_cap.div_ceil(64);
        debug_assert_eq!(self.centroid.len(), dim);
        debug_assert_eq!(self.rotated_centroid.len(), padded_dim);
        debug_assert_eq!(self.live_mask.len(), mask_words);
        debug_assert_eq!(self.row_ids.len(), padded_slots);
        debug_assert_eq!(self.res_norm_sqs.len(), padded_slots);
        debug_assert_eq!(self.scales.len(), padded_slots);
        debug_assert_eq!(self.codes.len(), padded_slots * rabitq_words);
        let has_ex = !self.ex_codes.is_empty();
        if has_ex {
            debug_assert_eq!(self.ex_codes.len(), padded_slots * rabitq_words);
            debug_assert_eq!(self.ex_scales.len(), padded_slots);
        }

        // Transpose 1-bit codes into 32-wide nibble blocks.
        let blocks = self.slot_cap.div_ceil(32);
        let groups = padded_dim / 4;
        let mut transposed = vec![0u8; blocks * groups * 16];
        for slot in 0..self.slot_cap {
            let block = slot / 32;
            for s in 0..groups {
                let mut nib = 0u8;
                for j in 0..4 {
                    let d = s * 4 + j;
                    let word = self.entry_code_word(slot, d / 64, rabitq_words);
                    if (word >> (d % 64)) & 1 != 0 {
                        nib |= 1 << j;
                    }
                }
                let byte_idx = block * groups * 16 + s * 16 + (slot % 32) / 2;
                if slot % 2 == 0 {
                    transposed[byte_idx] |= nib;
                } else {
                    transposed[byte_idx] |= nib << 4;
                }
            }
        }
        let f_errors: Vec<f32> = (0..padded_slots)
            .map(|i| {
                error_factor_from_factors(self.res_norm_sqs[i], self.scales[i], padded_dim)
            })
            .collect();

        // Row-id encoding: segment-run compression when all locals fit u16 and runs are sparse.
        let mut row_ids_raw = padded_slots == 0;
        let mut runs: Vec<(u32, u16)> = Vec::new();
        if !row_ids_raw {
            for &rid in &self.row_ids {
                let local = (rid & 0xFFFF_FFFF) as u32;
                if local >= 65_536 {
                    row_ids_raw = true;
                    break;
                }
                let seg = (rid >> 32) as u32;
                if let Some(last) = runs.last_mut()
                    && last.0 == seg
                {
                    if last.1 == u16::MAX {
                        row_ids_raw = true;
                        break;
                    }
                    last.1 += 1;
                } else {
                    if runs.len() >= u16::MAX as usize {
                        row_ids_raw = true;
                        break;
                    }
                    runs.push((seg, 1));
                }
            }
            if !row_ids_raw && runs.len() > padded_slots / 4 {
                row_ids_raw = true;
            }
        }

        let factor_overflows = |vals: &[f32]| -> bool {
            vals.iter().any(|&v| !v.is_finite() || v.abs() > 65504.0)
        };
        let mut factors_f32 = factor_overflows(&self.res_norm_sqs)
            || factor_overflows(&self.scales)
            || factor_overflows(&f_errors);
        if has_ex {
            factors_f32 |= factor_overflows(&self.ex_scales);
        }
        let centroid_unrepresentable = |vals: &[f32]| -> bool {
            vals.iter().any(|&x| {
                !x.is_finite()
                    || x.abs() > 65504.0
                    || (x != 0.0 && x.abs() < 6.1e-5)
            })
        };
        let centroids_f32 =
            centroid_unrepresentable(&self.centroid) || centroid_unrepresentable(&self.rotated_centroid);

        let mut flags = 0u8;
        if row_ids_raw {
            flags |= LEAF_FLAG_ROW_IDS_RAW;
        }
        if factors_f32 {
            flags |= LEAF_FLAG_FACTORS_F32;
        }
        if has_ex {
            flags |= LEAF_FLAG_HAS_EX_CODES;
        }
        if centroids_f32 {
            flags |= LEAF_FLAG_CENTROIDS_F32;
        }

        let attr_len = self.attr_block.len();
        assert!(
            attr_len <= 0x00FF_FFFF,
            "PackedLeafNode attr block too large: {attr_len} bytes"
        );
        let mut buf = Vec::new();
        match self.parent_id {
            Some(pid) => {
                buf.push(1);
                buf.push(flags);
                buf.extend_from_slice(&(mask_words as u16).to_le_bytes());
                buf.extend_from_slice(&(self.slot_cap as u32).to_le_bytes());
                buf.extend_from_slice(&pid.to_le_bytes());
            }
            None => {
                buf.push(0);
                buf.push(flags);
                buf.extend_from_slice(&(mask_words as u16).to_le_bytes());
                buf.extend_from_slice(&(self.slot_cap as u32).to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        buf.extend_from_slice(&(self.live_count as u32).to_le_bytes());
        buf.extend_from_slice(&self.stale_hint.to_le_bytes());
        buf.push(LEAF_FORMAT_VERSION);
        buf.extend_from_slice(&[
            attr_len as u8,
            (attr_len >> 8) as u8,
            (attr_len >> 16) as u8,
        ]);
        write_u64_le(&self.live_mask, &mut buf);
        if row_ids_raw {
            write_u64_le(&self.row_ids, &mut buf);
        } else {
            buf.extend_from_slice(&(runs.len() as u16).to_le_bytes());
            for &(seg, count) in &runs {
                buf.extend_from_slice(&seg.to_le_bytes());
                buf.extend_from_slice(&count.to_le_bytes());
            }
            for &rid in &self.row_ids {
                buf.extend_from_slice(&((rid & 0xFFFF) as u16).to_le_bytes());
            }
        }
        buf.extend_from_slice(&transposed);
        let write_factors = |buf: &mut Vec<u8>, vals: &[f32], ceil: bool| {
            if factors_f32 {
                write_f32_le(vals, buf);
            } else {
                for &v in vals {
                    let h = if ceil {
                        f32_to_f16_bits_ceil(v)
                    } else {
                        f32_to_f16_bits(v)
                    };
                    buf.extend_from_slice(&h.to_le_bytes());
                }
            }
        };
        write_factors(&mut buf, &self.res_norm_sqs, false);
        write_factors(&mut buf, &self.scales, false);
        write_factors(&mut buf, &f_errors, true);
        let write_centroid = |buf: &mut Vec<u8>, vals: &[f32]| {
            if centroids_f32 {
                write_f32_le(vals, buf);
            } else {
                for &v in vals {
                    buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
        };
        write_centroid(&mut buf, &self.centroid);
        write_centroid(&mut buf, &self.rotated_centroid);
        if has_ex {
            write_u64_le(&self.ex_codes, &mut buf);
            write_factors(&mut buf, &self.ex_scales, false);
        }
        buf.extend_from_slice(&self.attr_block);
        buf
    }

    pub fn decode(bytes: &[u8], dim: usize, padded_dim: usize, rabitq_words: usize) -> Result<Self> {
        let view = LeafNodeView::parse(bytes, dim, padded_dim, rabitq_words)?;
        let padded_slots = view.padded_slots;
        let mask_words = view.live_mask_bytes.len() / 8;
        let groups = padded_dim / 4;
        let mut codes = vec![0u64; padded_slots * rabitq_words];
        let mut slot_words = vec![0u64; rabitq_words];
        for slot in 0..padded_slots {
            slot_words.fill(0);
            let block = slot / 32;
            for s in 0..groups {
                let byte = view.codes_bytes[block * groups * 16 + s * 16 + (slot % 32) / 2];
                let nib = if slot % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                for j in 0..4 {
                    if (nib >> j) & 1 != 0 {
                        let d = s * 4 + j;
                        slot_words[d / 64] |= 1u64 << (d % 64);
                    }
                }
            }
            let tile = slot >> 3;
            let lane = slot & 7;
            for (w, &word) in slot_words.iter().enumerate() {
                codes[(tile * rabitq_words + w) * 8 + lane] = word;
            }
        }
        let row_ids = (0..padded_slots)
            .map(|slot| view.row_id(slot).raw())
            .collect();
        let factors_f32 = view.factors_f32();
        let res_norm_sqs = if factors_f32 {
            decode_f32_slice(view.res_norm_sqs_bytes, padded_slots)?
        } else {
            decode_f16_slice(view.res_norm_sqs_bytes, padded_slots)?
        };
        let scales = if factors_f32 {
            decode_f32_slice(view.scales_bytes, padded_slots)?
        } else {
            decode_f16_slice(view.scales_bytes, padded_slots)?
        };
        let (centroid, rotated_centroid) = if view.centroids_f32() {
            (
                decode_f32_slice(view.centroid_bytes, dim)?,
                decode_f32_slice(view.rotated_centroid_bytes, padded_dim)?,
            )
        } else {
            (
                decode_f16_slice(view.centroid_bytes, dim)?,
                decode_f16_slice(view.rotated_centroid_bytes, padded_dim)?,
            )
        };
        let (ex_codes, ex_scales) = if view.has_ex_codes() {
            let ex_codes = read_u64_le(
                view.ex_codes_bytes,
                padded_slots * rabitq_words,
            )?;
            let ex_scales = if factors_f32 {
                decode_f32_slice(view.ex_scales_bytes, padded_slots)?
            } else {
                decode_f16_slice(view.ex_scales_bytes, padded_slots)?
            };
            (ex_codes, ex_scales)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            parent_id: view.parent_id,
            slot_cap: view.slot_cap,
            live_count: view.live_count,
            stale_hint: view.stale_hint,
            live_mask: read_u64_le(view.live_mask_bytes, mask_words)?,
            centroid,
            rotated_centroid,
            row_ids,
            res_norm_sqs,
            scales,
            codes,
            ex_codes,
            ex_scales,
            attr_block: view.attr_bytes.to_vec(),
        })
    }

    /// Build a [`QuantizedEntry`] for `slot` (used for diagnostics/verification).
    pub fn quantized_entry(&self, slot: usize, rabitq_words: usize) -> QuantizedEntry {
        let code = (0..rabitq_words)
            .map(|w| self.entry_code_word(slot, w, rabitq_words))
            .collect();
        QuantizedEntry {
            res_norm_sq: self.res_norm_sqs[slot],
            scale: self.scales[slot],
            f_error: izzydb_rabitq::error_factor_from_factors(
                self.res_norm_sqs[slot],
                self.scales[slot],
                self.rotated_centroid.len(),
            ),
            code,
        }
    }
}
