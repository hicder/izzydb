//! Contiguous SoA arena for internal-node centroids (`FlatCentroidTree`).

use std::borrow::Cow;
use std::collections::HashMap;

use izzydb_core::config::NodeId;
use izzydb_core::simd::f32_to_f16_bits;

use super::internal::PackedInternalNode;
#[allow(unused_imports)]
use super::*;

/// Dense slice descriptor for one internal node inside a [`FlatCentroidTree`] arena.
///
/// ```text
/// FlatInternalSlice { node_id: 7, level: 1, parent_id: Some(3), subtree_count: 1024,
///                     child_start: 512, child_count: 128, codes_start: 4096,
///                     padded_start: 2048, has_codes: true }
/// // children live at arena[512..640]; RaBitQ codes at codes[4096..] (u64 words);
/// // popcounts/residual norms/scales (one entry per padded child) at [2048..]
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatInternalSlice {
    /// Internal node id.
    pub node_id: NodeId,
    /// Tree height above leaves (`>= 1`).
    pub level: u8,
    /// Parent internal node id (`None` for the root).
    pub parent_id: Option<NodeId>,
    /// Total live vector count in this node's subtree.
    pub subtree_count: u64,
    /// Start index of this node's children in the contiguous `child_ids` arena.
    pub child_start: usize,
    /// Number of children of this node.
    pub child_count: usize,
    /// Start index (in `u64` words) of this node's RaBitQ codes in the codes arena.
    pub codes_start: usize,
    /// Start index of this node's per-child factor arrays (popcounts, residual norms,
    /// scales) in their arenas; one entry per padded child, so this advances by
    /// `child_count.next_multiple_of(8)` per coded node, independent of `rabitq_words`.
    pub padded_start: usize,
    /// Whether RaBitQ child codes are populated for this node.
    pub has_codes: bool,
}

/// Contiguous structure-of-arrays arena over all internal nodes.
///
/// Replaces pointer-chased `HashMap<NodeId, PackedInternalNode>` lookups on the read path:
/// node slices are dense (`0..num_internals`), and child ids / centroids / RaBitQ codes are
/// single contiguous allocations scored with SIMD without per-node heap indirection.
///
/// ```text
/// let flat = FlatCentroidTree::build(&internal_cache, dim, rabitq_words);
/// if let Some(node) = flat.get(root_id) {
///     for (i, &child) in node.child_ids().iter().enumerate() {
///         let _centroid = node.child_centroid(i, dim);
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct FlatCentroidTree {
    /// Vector dimensionality of stored centroids.
    pub dim: usize,
    /// RaBitQ words per child code.
    pub rabitq_words: usize,
    /// Dense per-node slice descriptors indexed by dense internal index.
    pub slices: Vec<FlatInternalSlice>,
    /// `NodeId -> dense index` map (the only hash lookup, once per frontier node).
    pub index: HashMap<NodeId, usize>,
    /// Contiguous child node ids for all internal nodes concatenated.
    pub child_ids: Vec<NodeId>,
    /// Contiguous flat `[total_children * dim]` child centroids.
    pub child_centroids: Vec<f32>,
    /// Contiguous flat `[total_children * dim]` child centroids encoded as IEEE-754
    /// binary16 bits for fast SIMD routing.
    pub child_centroids_f16: Vec<u16>,
    /// Dense slice index into [`FlatCentroidTree::slices`] for each entry of `child_ids`,
    /// or `u32::MAX` when the child is not an internal node in this arena (e.g. a leaf).
    pub child_dense_idx: Vec<u32>,
    /// Whether every stored centroid coordinate is finite and within the safe `f16` range
    /// (`max_abs <= 32768.0`, and not globally tiny); when false, routing uses exact `f32`.
    pub f16_usable: bool,
    /// Contiguous RaBitQ child codes (8-wide tiled per node; empty where unsupported).
    pub child_codes: Vec<u64>,
    /// Per-child RaBitQ code popcounts, aligned with `child_codes` padding.
    pub child_code_popcounts: Vec<u32>,
    /// Per-child squared residual norms aligned with `child_codes` padding.
    pub child_res_norm_sqs: Vec<f32>,
    /// Per-child RaBitQ scales aligned with `child_codes` padding.
    pub child_scales: Vec<f32>,
}

/// Borrowed view of one internal node inside a [`FlatCentroidTree`].
#[derive(Debug, Clone, Copy)]
pub struct FlatNodeView<'a> {
    /// Arena tree being viewed.
    pub tree: &'a FlatCentroidTree,
    /// Dense slice descriptor for this node.
    pub slice: FlatInternalSlice,
}

impl FlatCentroidTree {
    /// Build the arena from a `HashMap<NodeId, PackedInternalNode>` snapshot.
    pub fn build(
        internals: &HashMap<NodeId, PackedInternalNode>,
        dim: usize,
        rabitq_words: usize,
    ) -> Self {
        let mut ids: Vec<NodeId> = internals.keys().copied().collect();
        ids.sort_unstable();
        let mut tree = Self {
            dim,
            rabitq_words,
            slices: Vec::with_capacity(ids.len()),
            index: HashMap::with_capacity(ids.len()),
            child_ids: Vec::new(),
            child_centroids: Vec::new(),
            child_centroids_f16: Vec::new(),
            child_dense_idx: Vec::new(),
            f16_usable: false,
            child_codes: Vec::new(),
            child_code_popcounts: Vec::new(),
            child_res_norm_sqs: Vec::new(),
            child_scales: Vec::new(),
        };
        let mut max_abs = 0.0f32;
        let mut all_finite = true;
        for id in ids {
            let node = &internals[&id];
            let (node_max_abs, node_finite) = tree.append_node(id, node);
            if node_max_abs > max_abs {
                max_abs = node_max_abs;
            }
            all_finite &= node_finite;
        }
        tree.child_dense_idx = tree
            .child_ids
            .iter()
            .map(|id| tree.index.get(id).copied().map_or(u32::MAX, |idx| idx as u32))
            .collect();
        tree.f16_usable =
            all_finite && max_abs <= 32768.0 && (max_abs == 0.0 || max_abs >= 1e-3);
        tree
    }

    fn append_node(&mut self, node_id: NodeId, node: &PackedInternalNode) -> (f32, bool) {
        let idx = self.slices.len();
        let child_start = self.child_ids.len();
        let has_codes = node.has_rabitq_codes();
        self.child_ids.extend_from_slice(&node.child_ids);
        self.child_centroids.extend_from_slice(&node.child_centroids);
        let mut max_abs = 0.0f32;
        let mut all_finite = true;
        self.child_centroids_f16
            .reserve(node.child_centroids.len());
        for &x in &node.child_centroids {
            if !x.is_finite() {
                all_finite = false;
            }
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
            self.child_centroids_f16.push(f32_to_f16_bits(x));
        }
        let codes_start = self.child_codes.len();
        let padded_start = self.child_code_popcounts.len();
        debug_assert_eq!(padded_start, self.child_res_norm_sqs.len());
        debug_assert_eq!(padded_start, self.child_scales.len());
        if has_codes {
            self.child_codes.extend_from_slice(&node.child_codes);
            self.child_code_popcounts
                .extend_from_slice(&node.child_code_popcounts);
            self.child_res_norm_sqs
                .extend_from_slice(&node.child_res_norm_sqs);
            self.child_scales.extend_from_slice(&node.child_scales);
        }
        self.index.insert(node_id, idx);
        self.slices.push(FlatInternalSlice {
            node_id,
            level: node.level,
            parent_id: node.parent_id,
            subtree_count: node.subtree_count,
            child_start,
            child_count: node.child_ids.len(),
            codes_start,
            padded_start,
            has_codes,
        });
        (max_abs, all_finite)
    }

    /// Number of internal nodes in the arena.
    pub fn node_count(&self) -> usize {
        self.slices.len()
    }

    /// Look up a node view by `NodeId`.
    pub fn get(&self, node_id: NodeId) -> Option<FlatNodeView<'_>> {
        let &idx = self.index.get(&node_id)?;
        Some(FlatNodeView {
            tree: self,
            slice: self.slices[idx],
        })
    }

    /// Look up a node view by dense slice index (no hash lookup).
    pub fn get_dense(&self, dense_idx: usize) -> FlatNodeView<'_> {
        FlatNodeView {
            tree: self,
            slice: self.slices[dense_idx],
        }
    }

    /// Dense slice index of `root_id`, if present in this arena.
    pub fn root_dense_idx(&self, root_id: NodeId) -> Option<usize> {
        self.index.get(&root_id).copied()
    }
}


impl<'a> FlatNodeView<'a> {
    /// Tree level of this node.
    pub fn level(&self) -> u8 {
        self.slice.level
    }

    /// Number of children of this node.
    pub fn child_count(&self) -> usize {
        self.slice.child_count
    }

    /// Child node ids of this node.
    pub fn child_ids(&self) -> &'a [NodeId] {
        &self.tree.child_ids[self.slice.child_start..self.slice.child_start + self.slice.child_count]
    }

    /// Exact `f32` centroid of child `idx`.
    pub fn child_centroid(&self, idx: usize, dim: usize) -> &'a [f32] {
        let start = (self.slice.child_start + idx) * dim;
        &self.tree.child_centroids[start..start + dim]
    }

    /// Contiguous `[child_count * dim]` child centroids encoded as IEEE-754 binary16 bits.
    pub fn child_centroids_f16(&self) -> &'a [u16] {
        let dim = self.tree.dim;
        let start = self.slice.child_start * dim;
        let len = self.slice.child_count * dim;
        &self.tree.child_centroids_f16[start..start + len]
    }

    /// Dense slice indices for each child, or `u32::MAX` for non-internal/absent children.
    pub fn child_dense_indices(&self) -> &'a [u32] {
        let start = self.slice.child_start;
        &self.tree.child_dense_idx[start..start + self.slice.child_count]
    }

    /// Whether RaBitQ child codes are populated for this node.
    pub fn has_rabitq_codes(&self) -> bool {
        self.slice.has_codes
    }

    fn padded_n(&self) -> usize {
        self.slice.child_count.next_multiple_of(8)
    }

    /// Borrow this node's RaBitQ child codes as little-endian bytes.
    pub fn child_codes_bytes(&self) -> Cow<'a, [u8]> {
        let padded = self.padded_n();
        let words = self.tree.rabitq_words;
        let start = self.slice.codes_start;
        let slice = &self.tree.child_codes[start..start + padded * words];
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(slice))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(slice.len() * 8);
            write_u64_le(slice, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow this node's child code popcounts (`u32`) as little-endian bytes.
    pub fn child_code_popcounts_bytes(&self) -> Cow<'a, [u8]> {
        let padded = self.padded_n();
        let start = self.slice.padded_start;
        let slice = &self.tree.child_code_popcounts[start..start + padded];
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(slice))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(slice.len() * 4);
            write_u32_le(slice, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow this node's child residual norms as little-endian bytes.
    pub fn child_res_norm_sqs_bytes(&self) -> Cow<'a, [u8]> {
        let padded = self.padded_n();
        let start = self.slice.padded_start;
        let slice = &self.tree.child_res_norm_sqs[start..start + padded];
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(slice))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(slice.len() * 4);
            write_f32_le(slice, &mut out);
            Cow::Owned(out)
        }
    }

    /// Borrow this node's child scales as little-endian bytes.
    pub fn child_scales_bytes(&self) -> Cow<'a, [u8]> {
        let padded = self.padded_n();
        let start = self.slice.padded_start;
        let slice = &self.tree.child_scales[start..start + padded];
        #[cfg(target_endian = "little")]
        {
            Cow::Borrowed(bytemuck::cast_slice(slice))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(slice.len() * 4);
            write_f32_le(slice, &mut out);
            Cow::Owned(out)
        }
    }
}

impl FlatCentroidTree {
    /// Rebuild the arena from a fresh `HashMap` snapshot (used after commits that changed
    /// internal-node fanouts).
    pub fn rebuild(&mut self, internals: &HashMap<NodeId, PackedInternalNode>) {
        *self = Self::build(internals, self.dim, self.rabitq_words);
    }

    /// Incrementally update one node's slice in place when its fanout and code presence are
    /// unchanged (the common centroid-propagation case). Returns `false` when a full
    /// [`FlatCentroidTree::rebuild`] is required instead.
    pub fn upsert_node(&mut self, node_id: NodeId, node: &PackedInternalNode) -> bool {
        let Some(&idx) = self.index.get(&node_id) else {
            return false;
        };
        let slice = self.slices[idx];
        if slice.child_count != node.child_ids.len() || slice.has_codes != node.has_rabitq_codes() {
            return false;
        }
        let dim = self.dim;
        let words = self.rabitq_words;
        self.child_ids[slice.child_start..slice.child_start + slice.child_count]
            .copy_from_slice(&node.child_ids);
        let cstart = slice.child_start * dim;
        self.child_centroids[cstart..cstart + slice.child_count * dim]
            .copy_from_slice(&node.child_centroids);
        let mut node_usable = true;
        for (dst, &x) in self.child_centroids_f16[cstart..cstart + slice.child_count * dim]
            .iter_mut()
            .zip(node.child_centroids.iter())
        {
            if !x.is_finite() || x.abs() > 32768.0 {
                node_usable = false;
            }
            *dst = f32_to_f16_bits(x);
        }
        if !node_usable {
            self.f16_usable = false;
        }
        for (slot, &child_id) in node.child_ids.iter().enumerate() {
            let dense = self.index.get(&child_id).map_or(u32::MAX, |&idx| idx as u32);
            self.child_dense_idx[slice.child_start + slot] = dense;
        }
        self.slices[idx].subtree_count = node.subtree_count;
        self.slices[idx].parent_id = node.parent_id;
        self.slices[idx].level = node.level;
        if slice.has_codes {
            let padded = slice.child_count.next_multiple_of(8);
            self.child_codes[slice.codes_start..slice.codes_start + padded * words]
                .copy_from_slice(&node.child_codes);
            self.child_code_popcounts[slice.padded_start..slice.padded_start + padded]
                .copy_from_slice(&node.child_code_popcounts);
            self.child_res_norm_sqs[slice.padded_start..slice.padded_start + padded]
                .copy_from_slice(&node.child_res_norm_sqs);
            self.child_scales[slice.padded_start..slice.padded_start + padded]
                .copy_from_slice(&node.child_scales);
        }
        true
    }
}
