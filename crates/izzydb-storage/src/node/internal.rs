//! Packed internal ANN nodes.

use std::borrow::Cow;

use izzydb_core::config::{DistanceMetric, NodeId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::metric::compute_weighted_centroid_flat;
use izzydb_rabitq::{EncodeScratch, RabitqQuantizer};

use super::*;

/// Packed internal tree node stored in `default[0x02 || node_id]` and cached in RAM.
///
/// Holds child pointers, subtree weights, exact `f32` child centroids, and optional
/// 8-wide SIMD-tiled 1-bit RaBitQ codes encoded against the collection's global routing
/// reference centroid so `L2Squared` and `Cosine` traversal scans compact L3-resident codes
/// before re-scoring top candidates with exact `f32`.
///
/// ```text
/// PackedInternalNode {
///   level: 1, parent_id: Some(1), subtree_count: 1024,
///   child_ids: [2, 3], child_centroids: [...],
///   child_codes: [8-wide tiled words], child_res_norm_sqs: [...], child_scales: [...]
/// }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PackedInternalNode {
    /// Tree height above leaves (`>= 1`).
    pub level: u8,
    /// Parent internal node id (`None` for the root).
    pub parent_id: Option<NodeId>,
    /// Total live vector count in this node's subtree (approximate under lazy tombstones).
    pub subtree_count: u64,
    /// Weighted centroid across all children.
    pub centroid: Vec<f32>,
    /// Sorted child node ids.
    pub child_ids: Vec<NodeId>,
    /// Per-child subtree counts aligned with `child_ids`.
    pub child_subtree_counts: Vec<u64>,
    /// Flat row-major `[n * dim]` `f32` child centroids aligned with `child_ids`.
    pub child_centroids: Vec<f32>,
    /// 8-wide SIMD-tiled 1-bit RaBitQ codes for children (`padded_n * rabitq_words` words; empty when disabled).
    pub child_codes: Vec<u64>,
    /// Per-child RaBitQ code popcounts padded to `padded_n = n.next_multiple_of(8)`.
    pub child_code_popcounts: Vec<u32>,
    /// Per-child squared residual norms `||c_child - routing_ref||^2` padded to `padded_n`.
    pub child_res_norm_sqs: Vec<f32>,
    /// Per-child RaBitQ scale factors padded to `padded_n`.
    pub child_scales: Vec<f32>,
}

impl PackedInternalNode {
    /// Construct a [`PackedInternalNode`] from `(child_id, subtree_count, centroid)` entries,
    /// sorting children by `NodeId` and computing `subtree_count` and weighted `centroid`.
    pub fn from_children(
        level: u8,
        parent_id: Option<NodeId>,
        children: &[(NodeId, u64, &[f32])],
        dim: usize,
        metric: DistanceMetric,
    ) -> Self {
        let mut sorted: Vec<(NodeId, u64, &[f32])> = children.to_vec();
        sorted.sort_unstable_by_key(|&(id, _, _)| id);

        let n = sorted.len();
        let mut child_ids = Vec::with_capacity(n);
        let mut child_subtree_counts = Vec::with_capacity(n);
        let mut child_centroids = Vec::with_capacity(n * dim);
        let mut subtree_count = 0u64;

        for (cid, sub, cent) in sorted {
            debug_assert_eq!(cent.len(), dim);
            child_ids.push(cid);
            child_subtree_counts.push(sub);
            child_centroids.extend_from_slice(cent);
            subtree_count += sub;
        }

        let centroid = compute_weighted_centroid_flat(
            &child_centroids,
            &child_subtree_counts,
            dim,
            metric,
        );

        Self {
            level,
            parent_id,
            subtree_count,
            centroid,
            child_ids,
            child_subtree_counts,
            child_centroids,
            child_codes: Vec::new(),
            child_code_popcounts: Vec::new(),
            child_res_norm_sqs: Vec::new(),
            child_scales: Vec::new(),
        }
    }

    /// Return `true` when 8-wide RaBitQ routing codes are populated for all children.
    #[inline]
    pub fn has_rabitq_codes(&self) -> bool {
        !self.child_codes.is_empty()
    }

    /// Clear any populated RaBitQ child codes.
    pub fn clear_child_codes(&mut self) {
        self.child_codes.clear();
        self.child_code_popcounts.clear();
        self.child_res_norm_sqs.clear();
        self.child_scales.clear();
    }

    /// Encode all `child_centroids` into 8-wide SIMD-tiled 1-bit RaBitQ codes relative to `routing_ref`.
    pub fn rebuild_child_codes(
        &mut self,
        quantizer: &RabitqQuantizer,
        routing_ref: &[f32],
        dim: usize,
    ) {
        let n = self.child_ids.len();
        if n == 0 || dim == 0 {
            self.clear_child_codes();
            return;
        }
        let padded_n = n.next_multiple_of(8);
        let words = quantizer.num_words();
        self.child_codes.resize(padded_n * words, 0);
        self.child_codes.fill(0);
        self.child_code_popcounts.resize(padded_n, 0);
        self.child_code_popcounts.fill(0);
        self.child_res_norm_sqs.resize(padded_n, 0.0);
        self.child_res_norm_sqs.fill(0.0);
        self.child_scales.resize(padded_n, 0.0);
        self.child_scales.fill(0.0);

        let mut scratch = EncodeScratch::default();
        let mut code = vec![0u64; words];
        for i in 0..n {
            let (res_norm_sq, scale, popcnt) = quantizer.encode_into_with_popcnt(
                &self.child_centroids[i * dim..(i + 1) * dim],
                routing_ref,
                &mut scratch,
                &mut code,
            );
            self.child_res_norm_sqs[i] = res_norm_sq;
            self.child_scales[i] = scale;
            self.child_code_popcounts[i] = popcnt;
            let tile = i >> 3;
            let lane = i & 7;
            for (w, &cw) in code.iter().enumerate() {
                self.child_codes[(tile * words + w) * 8 + lane] = cw;
            }
        }
    }

    /// Update the RaBitQ code for an existing child at `idx`, rebuilding all slots if uninitialized.
    pub fn encode_child_at(
        &mut self,
        idx: usize,
        quantizer: &RabitqQuantizer,
        routing_ref: &[f32],
        dim: usize,
    ) {
        let padded_n = self.child_ids.len().next_multiple_of(8);
        let words = quantizer.num_words();
        if self.child_codes.len() != padded_n * words
            || self.child_code_popcounts.len() != padded_n
            || self.child_res_norm_sqs.len() != padded_n
            || self.child_scales.len() != padded_n
        {
            self.rebuild_child_codes(quantizer, routing_ref, dim);
            return;
        }
        let mut scratch = EncodeScratch::default();
        let mut code = vec![0u64; words];
        let (res_norm_sq, scale, popcnt) = quantizer.encode_into_with_popcnt(
            &self.child_centroids[idx * dim..(idx + 1) * dim],
            routing_ref,
            &mut scratch,
            &mut code,
        );
        self.child_res_norm_sqs[idx] = res_norm_sq;
        self.child_scales[idx] = scale;
        self.child_code_popcounts[idx] = popcnt;
        let tile = idx >> 3;
        let lane = idx & 7;
        for (w, &cw) in code.iter().enumerate() {
            self.child_codes[(tile * words + w) * 8 + lane] = cw;
        }
    }

    /// Borrow `child_codes` as little-endian bytes for RaBitQ SIMD kernels.
    #[inline]
    pub fn child_codes_bytes(&self) -> Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(&self.child_codes))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(self.child_codes.len() * 8);
            write_u64_le(&self.child_codes, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow `child_code_popcounts` as little-endian `u32` bytes.
    #[inline]
    pub fn child_code_popcounts_bytes(&self) -> Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(&self.child_code_popcounts))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(self.child_code_popcounts.len() * 4);
            write_u32_le(&self.child_code_popcounts, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow `child_res_norm_sqs` as little-endian `f32` bytes.
    #[inline]
    pub fn child_res_norm_sqs_bytes(&self) -> Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(&self.child_res_norm_sqs))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(self.child_res_norm_sqs.len() * 4);
            write_f32_le(&self.child_res_norm_sqs, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow `child_scales` as little-endian `f32` bytes.
    #[inline]
    pub fn child_scales_bytes(&self) -> Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(&self.child_scales))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(self.child_scales.len() * 4);
            write_f32_le(&self.child_scales, &mut out);
            Cow::Owned(out)
        }
    }

    pub fn entry_count(&self) -> usize {
        self.child_ids.len()
    }

    #[inline]
    pub fn child_centroid(&self, idx: usize, dim: usize) -> &[f32] {
        &self.child_centroids[idx * dim..(idx + 1) * dim]
    }

    pub fn upsert_child(
        &mut self,
        child_id: NodeId,
        subtree_count: u64,
        centroid: &[f32],
        dim: usize,
    ) {
        debug_assert_eq!(centroid.len(), dim);
        match self.child_ids.binary_search(&child_id) {
            Ok(idx) => {
                self.child_subtree_counts[idx] = subtree_count;
                self.child_centroids[idx * dim..(idx + 1) * dim].copy_from_slice(centroid);
            }
            Err(idx) => {
                self.child_ids.insert(idx, child_id);
                self.child_subtree_counts.insert(idx, subtree_count);
                self.child_centroids
                    .splice(idx * dim..idx * dim, centroid.iter().copied());
            }
        }
    }

    pub fn remove_child(&mut self, child_id: NodeId, dim: usize) -> Option<(u64, Vec<f32>)> {
        let idx = self.child_ids.binary_search(&child_id).ok()?;
        self.child_ids.remove(idx);
        let sub = self.child_subtree_counts.remove(idx);
        let centroid = self
            .child_centroids
            .drain(idx * dim..(idx + 1) * dim)
            .collect();
        Some((sub, centroid))
    }

    pub fn recompute_stats(&mut self, dim: usize, metric: DistanceMetric) {
        self.subtree_count = self.child_subtree_counts.iter().sum();
        self.centroid = compute_weighted_centroid_flat(
            &self.child_centroids,
            &self.child_subtree_counts,
            dim,
            metric,
        );
    }

    pub fn encode(&self, dim: usize, rabitq_words: usize) -> Vec<u8> {
        let n = self.child_ids.len();
        debug_assert_eq!(self.centroid.len(), dim);
        debug_assert_eq!(self.child_subtree_counts.len(), n);
        debug_assert_eq!(self.child_centroids.len(), n * dim);

        let has_rabitq = self.has_rabitq_codes();
        let padded_n = n.next_multiple_of(8);
        let rabitq_bytes = if has_rabitq {
            debug_assert_eq!(self.child_codes.len(), padded_n * rabitq_words);
            debug_assert_eq!(self.child_code_popcounts.len(), padded_n);
            debug_assert_eq!(self.child_res_norm_sqs.len(), padded_n);
            debug_assert_eq!(self.child_scales.len(), padded_n);
            padded_n * (rabitq_words * 8 + 12)
        } else {
            0
        };

        let total = INTERNAL_HEADER_LEN + n * 12 + (1 + n) * dim * 4 + rabitq_bytes;
        let mut buf = Vec::with_capacity(total);
        buf.push(self.level);
        match self.parent_id {
            Some(pid) => {
                buf.push(1);
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&(n as u32).to_le_bytes());
                buf.extend_from_slice(&pid.to_le_bytes());
                buf.extend_from_slice(&[INTERNAL_FORMAT_VERSION, u8::from(has_rabitq), 0, 0]);
            }
            None => {
                buf.push(0);
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&(n as u32).to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&[INTERNAL_FORMAT_VERSION, u8::from(has_rabitq), 0, 0]);
            }
        }
        buf.extend_from_slice(&self.subtree_count.to_le_bytes());
        write_u64_le(&self.child_subtree_counts, &mut buf);
        write_u32_le(&self.child_ids, &mut buf);
        write_f32_le(&self.centroid, &mut buf);
        write_f32_le(&self.child_centroids, &mut buf);
        if has_rabitq {
            write_u64_le(&self.child_codes, &mut buf);
            write_u32_le(&self.child_code_popcounts, &mut buf);
            write_f32_le(&self.child_res_norm_sqs, &mut buf);
            write_f32_le(&self.child_scales, &mut buf);
        }
        buf
    }

    pub fn decode(bytes: &[u8], dim: usize, rabitq_words: usize) -> Result<Self> {
        if bytes.len() < INTERNAL_HEADER_LEN {
            return Err(TreeError::CorruptedData(format!(
                "PackedInternalNode header too short: {}",
                bytes.len()
            )));
        }
        let level = bytes[0];
        let parent_id = decode_parent_flag(bytes[1], &bytes[8..12])?;
        let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let subtree_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        if bytes[12] != INTERNAL_FORMAT_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported PackedInternalNode format version {} (expected {INTERNAL_FORMAT_VERSION}); recreate the collection",
                bytes[12]
            )));
        }
        let has_rabitq = match bytes[13] {
            0 => false,
            1 => true,
            other => {
                return Err(TreeError::CorruptedData(format!(
                    "invalid PackedInternalNode has_rabitq flag: {other}"
                )));
            }
        };
        if bytes[14] != 0 || bytes[15] != 0 {
            return Err(TreeError::CorruptedData(
                "invalid PackedInternalNode reserved bytes".into(),
            ));
        }

        let padded_n = n.next_multiple_of(8);
        let rabitq_bytes = if has_rabitq {
            padded_n * (rabitq_words * 8 + 12)
        } else {
            0
        };
        let expected = INTERNAL_HEADER_LEN + n * 12 + (1 + n) * dim * 4 + rabitq_bytes;
        if bytes.len() != expected {
            return Err(TreeError::CorruptedData(format!(
                "PackedInternalNode expected {expected} bytes, got {}",
                bytes.len()
            )));
        }

        let mut off = INTERNAL_HEADER_LEN;
        let child_subtree_counts = read_u64_le(&bytes[off..off + n * 8], n)?;
        off += n * 8;
        let child_ids = read_u32_le(&bytes[off..off + n * 4], n)?;
        off += n * 4;
        let centroid = read_f32_le(&bytes[off..off + dim * 4], dim)?;
        off += dim * 4;
        let child_centroids = read_f32_le(&bytes[off..off + n * dim * 4], n * dim)?;
        off += n * dim * 4;

        let (child_codes, child_code_popcounts, child_res_norm_sqs, child_scales) = if has_rabitq {
            let codes = read_u64_le(&bytes[off..off + padded_n * rabitq_words * 8], padded_n * rabitq_words)?;
            off += padded_n * rabitq_words * 8;
            let popcounts = read_u32_le(&bytes[off..off + padded_n * 4], padded_n)?;
            off += padded_n * 4;
            let res_norm_sqs = read_f32_le(&bytes[off..off + padded_n * 4], padded_n)?;
            off += padded_n * 4;
            let scales = read_f32_le(&bytes[off..off + padded_n * 4], padded_n)?;
            (codes, popcounts, res_norm_sqs, scales)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            level,
            parent_id,
            subtree_count,
            centroid,
            child_ids,
            child_subtree_counts,
            child_centroids,
            child_codes,
            child_code_popcounts,
            child_res_norm_sqs,
            child_scales,
        })
    }
}
