
use std::collections::HashMap;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use izzydb::config::{NodeId, RowId, TreeConfig};
use izzydb::error::{Result, TreeError};
use izzydb::metric::compute_mean_centroid;
use izzydb::node::{AnnMeta, PackedInternalNode};
use izzydb::search::route_to_leaf_with;

mod partition;
mod skeleton;
pub(crate) use partition::build_tree_partitioned;
use skeleton::*;

#[derive(Debug, Clone, Copy)]
pub struct VecEntry {
    pub row_id: RowId,
    pub vec_idx: u32,
}

pub struct AssignedLeaf {
    pub leaf_id: NodeId,
    pub parent_id: Option<NodeId>,
    pub centroid: Vec<f32>,
    pub entries: Vec<VecEntry>,
}

pub struct BuiltTree {
    pub meta: AnnMeta,
    pub routing_ref: Option<Vec<f32>>,
    pub internal_nodes: Vec<(NodeId, PackedInternalNode)>,
    pub leaves: Vec<AssignedLeaf>,
}

#[inline]
pub fn read_vector_at(vectors_bytes: &[u8], vec_idx: u32, dim: usize) -> &[f32] {
    let start = (vec_idx as usize) * dim * 4;
    let slice = &vectors_bytes[start..start + dim * 4];
    bytemuck::cast_slice(slice)
}

#[allow(clippy::too_many_arguments)]
pub fn build_tree_and_assign(
    entries: &[VecEntry],
    vectors_bytes: &[u8],
    config: &TreeConfig,
    fill_factor: f32,
    train_sample: usize,
    memory_budget_bytes: usize,
    rabitq_seed: u64,
    pool: &rayon::ThreadPool,
) -> Result<BuiltTree> {
    let dim = config.dim;
    let metric = config.metric;
    let n = entries.len();

    if n == 0 {
        let meta = AnnMeta {
            root_id: 1,
            root_level: 0,
            next_node_id: 2,
            dim: dim as u32,
            metric,
            num_vectors: 0,
            rabitq_seed,
            rabitq_bits: config.rabitq_bits,
            stale_rows: 0,
            vacuum_epoch: 0,
            vacuum_cursor: 0,
            num_leaf_entries: 0,
            max_replicas: 1,
            vector_dtype: config.vector_storage_dtype,
        };
        let root_leaf = AssignedLeaf {
            leaf_id: 1,
            parent_id: None,
            centroid: vec![0.0; dim],
            entries: Vec::new(),
        };
        return Ok(BuiltTree {
            meta,
            routing_ref: None,
            internal_nodes: Vec::new(),
            leaves: vec![root_leaf],
        });
    }

    if n <= config.max_leaf_size {
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by_key(|e| e.row_id);
        let vec_refs: Vec<&[f32]> = sorted
            .iter()
            .map(|e| read_vector_at(vectors_bytes, e.vec_idx, dim))
            .collect();
        let centroid = compute_mean_centroid(&vec_refs, dim, metric);
        let leaf = AssignedLeaf {
            leaf_id: 1,
            parent_id: None,
            centroid,
            entries: sorted,
        };
        let meta = AnnMeta {
            root_id: 1,
            root_level: 0,
            next_node_id: 2,
            dim: dim as u32,
            metric,
            num_vectors: n as u64,
            rabitq_seed,
            rabitq_bits: config.rabitq_bits,
            stale_rows: 0,
            vacuum_epoch: 0,
            vacuum_cursor: 0,
            num_leaf_entries: 0,
            max_replicas: 1,
            vector_dtype: config.vector_storage_dtype,
        };
        let routing_ref =
            (metric != izzydb::config::DistanceMetric::DotProduct).then(|| leaf.centroid.clone());
        return Ok(BuiltTree {
            meta,
            routing_ref,
            internal_nodes: Vec::new(),
            leaves: vec![leaf],
        });
    }

    let target_leaf_size = ((fill_factor * config.max_leaf_size as f32).round() as usize)
        .clamp(config.min_leaf_size, config.max_leaf_size);

    let max_sample_by_mem = (memory_budget_bytes / 2)
        .max(16 * 1024 * 1024)
        / (dim * 4).max(4);
    let sample_cap = train_sample
        .max(config.max_leaf_size * 4)
        .max(2_000_000usize.min(n))
        .min(max_sample_by_mem)
        .max(2);
    let sample_n = n.min(sample_cap);

    let sample_entries = sample_vec_entries(entries, sample_n, rabitq_seed);
    let sample_refs: Vec<&[f32]> = sample_entries
        .iter()
        .map(|e| read_vector_at(vectors_bytes, e.vec_idx, dim))
        .collect();

    let skel_leaves = build_skeleton_leaves(
        &sample_refs,
        n,
        sample_n,
        target_leaf_size,
        config.min_leaf_size,
        dim,
        metric,
        pool,
    );
    debug_assert!(skel_leaves.len() >= 2);

    let mut tree = build_skeleton_hierarchy(skel_leaves, config);

    let route_meta = AnnMeta {
        root_id: tree.root_idx as NodeId,
        root_level: tree.root_level,
        next_node_id: 0,
        dim: dim as u32,
        metric,
        num_vectors: n as u64,
        rabitq_seed,
        rabitq_bits: config.rabitq_bits,
        stale_rows: 0,
        vacuum_epoch: 0,
        vacuum_cursor: 0,
        num_leaf_entries: 0,
        max_replicas: 1,
        vector_dtype: config.vector_storage_dtype,
    };
    let route_cache = tree.build_routing_cache(dim, metric);

    let mut assigned_leaf_for_entry = vec![0usize; n];
    pool.install(|| -> Result<()> {
        assigned_leaf_for_entry
            .par_chunks_mut(4096)
            .zip(entries.par_chunks(4096))
            .try_for_each(|(out_chunk, entry_chunk)| -> Result<()> {
                for (out, entry) in out_chunk.iter_mut().zip(entry_chunk.iter()) {
                    let v = read_vector_at(vectors_bytes, entry.vec_idx, dim);
                    let lid = route_to_leaf_with(
                        |nid| {
                            route_cache.get(&nid).ok_or_else(|| {
                                TreeError::CorruptedData(format!("missing skeleton node {nid}"))
                            })
                        },
                        &route_meta,
                        v,
                        config.insert_beam_width,
                        config,
                    )?;
                    *out = lid as usize;
                }
                Ok(())
            })
    })?;
    drop(route_cache);

    let num_skel_leaves = tree.leaves.len();
    let mut counts = vec![0usize; num_skel_leaves];
    for &leaf_idx in &assigned_leaf_for_entry {
        counts[leaf_idx] += 1;
    }
    for (idx, leaf) in tree.leaves.iter_mut().enumerate() {
        leaf.entries = Vec::with_capacity(counts[idx]);
    }
    for (&entry, &leaf_idx) in entries.iter().zip(assigned_leaf_for_entry.iter()) {
        tree.leaves[leaf_idx].entries.push(entry);
    }
    drop(assigned_leaf_for_entry);

    tree.repair(vectors_bytes, config, target_leaf_size, pool)?;
    Ok(tree.finalize(dim, metric, rabitq_seed, config.rabitq_bits, config.vector_storage_dtype, pool))
}

/// One spilled secondary-replica record for the external sorter, keyed by
/// `(leaf_id, row_id)` so emission can merge-join replicas with primaries per leaf
/// in a single streaming pass (bounded RAM at any scale).
#[derive(Debug, Clone, Copy)]
pub struct ReplicaSortItem {
    /// Target leaf receiving the replica.
    pub leaf_id: NodeId,
    /// Replicated row (dense final RowId at import-emit time).
    pub row_id: RowId,
    /// Staged vector index of the source entry (same mapping primaries use).
    pub vec_idx: u32,
}

impl crate::common::sorter::SortItem for ReplicaSortItem {
    fn cmp_key(a: &Self, b: &Self) -> std::cmp::Ordering {
        a.leaf_id
            .cmp(&b.leaf_id)
            .then_with(|| a.row_id.raw().cmp(&b.row_id.raw()))
    }

    fn estimated_bytes(&self) -> usize {
        16
    }

    fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&self.leaf_id.to_le_bytes())?;
        w.write_all(&self.row_id.raw().to_le_bytes())?;
        w.write_all(&self.vec_idx.to_le_bytes())
    }

    fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Option<Self>> {
        use std::io::ErrorKind;
        let mut b4 = [0u8; 4];
        match r.read_exact(&mut b4) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let leaf_id = u32::from_le_bytes(b4);
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let row_id = RowId::from_raw(u64::from_le_bytes(b8));
        r.read_exact(&mut b4)?;
        Ok(Some(Self {
            leaf_id,
            row_id,
            vec_idx: u32::from_le_bytes(b4),
        }))
    }
}

/// Whether boundary/SOAR secondary replication applies to this built tree.
pub fn replica_selection_enabled(config: &TreeConfig, tree: &BuiltTree) -> bool {
    config.max_replicas > 1
        && config.boundary_epsilon > 0.0
        && tree.meta.root_level > 0
        && !tree.internal_nodes.is_empty()
}

/// Target leaf indices for `entry`'s secondary replicas (shared selection core for
/// both the in-RAM append path and the spilling import-emit path).
pub fn secondary_replica_targets(
    tree: &BuiltTree,
    config: &TreeConfig,
    dim: usize,
    internal_map: &HashMap<NodeId, &PackedInternalNode>,
    leaf_index: &HashMap<NodeId, usize>,
    _entry: &VecEntry,
    vec: &[f32],
) -> Vec<usize> {
    let Ok(candidates) = izzydb::search::search_leaves_with(
        |nid| {
            internal_map.get(&nid).copied().ok_or_else(|| {
                izzydb::error::TreeError::CorruptedData(format!(
                    "missing skeleton node {nid}"
                ))
            })
        },
        &tree.meta,
        vec,
        8,
        16,
        config,
    ) else {
        return Vec::new();
    };
    if candidates.len() < 2 {
        return Vec::new();
    }
    let mut centroids: Vec<f32> = Vec::with_capacity(candidates.len() * dim);
    let mut valid: Vec<(NodeId, f32)> = Vec::with_capacity(candidates.len());
    for &(lid, d) in &candidates {
        if let Some(&idx) = leaf_index.get(&lid) {
            centroids.extend_from_slice(&tree.leaves[idx].centroid);
            valid.push((lid, d));
        }
    }
    if valid.len() < 2 {
        return Vec::new();
    }
    let secondaries = izzydb::select_secondary_leaves(
        vec,
        &valid,
        &centroids,
        dim,
        config.metric,
        config.max_replicas,
        config.boundary_epsilon,
        config.soar_lambda,
        config.enable_rng_pruning,
    );
    let mut targets: Vec<usize> = Vec::with_capacity(secondaries.len());
    for lid in secondaries {
        if let Some(&idx) = leaf_index.get(&lid) {
            targets.push(idx);
        }
    }
    targets
}

/// Append boundary/SOAR secondary replica entries to `tree.leaves` and recount meta.
///
/// Selection runs in parallel over all primary entries (rayon); the apply phase is
/// grouped by target leaf so per-leaf RowId uniqueness sets exist only for one leaf
/// at a time (bounded by leaf size, never a full-dataset clone). This in-RAM path
/// serves the append builder, which already materializes the tree in RAM; the
/// import path spills replicas through the external sorter instead (see
/// `pipeline::ann::emit_ann_leaf_ssts`).
///
/// `read_vec` maps an entry to its (already metric-prepared) staged vector.
pub fn append_secondary_replicas<'v>(
    tree: &mut BuiltTree,
    config: &TreeConfig,
    dim: usize,
    read_vec: impl Fn(&VecEntry) -> &'v [f32] + Sync,
) {
    tree.meta.max_replicas = config.max_replicas;
    if replica_selection_enabled(config, tree) {
        let internal_map: HashMap<NodeId, &PackedInternalNode> =
            tree.internal_nodes.iter().map(|(id, n)| (*id, n)).collect();
        let leaf_index: HashMap<NodeId, usize> = tree
            .leaves
            .iter()
            .enumerate()
            .map(|(i, l)| (l.leaf_id, i))
            .collect();
        // Phase 1 (parallel, immutable): choose (target_leaf_idx, entry) pairs.
        let mut additions: Vec<(usize, VecEntry)> = tree
            .leaves
            .par_iter()
            .map(|leaf| {
                let mut per_leaf: Vec<(usize, VecEntry)> = Vec::new();
                for entry in &leaf.entries {
                    let vec = read_vec(entry);
                    for idx in secondary_replica_targets(
                        tree,
                        config,
                        dim,
                        &internal_map,
                        &leaf_index,
                        entry,
                        vec,
                    ) {
                        per_leaf.push((idx, *entry));
                    }
                }
                per_leaf
            })
            .flatten()
            .collect();
        // Phase 2 (mutable): grouped apply with per-leaf uniqueness + capacity cap.
        additions.sort_unstable_by_key(|&(idx, e)| (idx, e.row_id.raw()));
        let cap = izzydb::leaf_replica_cap(config.max_leaf_size);
        let mut start = 0usize;
        while start < additions.len() {
            let idx = additions[start].0;
            let mut end = start + 1;
            while end < additions.len() && additions[end].0 == idx {
                end += 1;
            }
            let mut seen: std::collections::HashSet<RowId> =
                tree.leaves[idx].entries.iter().map(|e| e.row_id).collect();
            for &(_, entry) in &additions[start..end] {
                if seen.contains(&entry.row_id) || tree.leaves[idx].entries.len() >= cap {
                    continue;
                }
                seen.insert(entry.row_id);
                tree.leaves[idx].entries.push(entry);
            }
            start = end;
        }
    }
    tree.meta.num_leaf_entries = tree.leaves.iter().map(|l| l.entries.len() as u64).sum();
}

fn sample_vec_entries(entries: &[VecEntry], sample_n: usize, seed: u64) -> Vec<VecEntry> {
    let n = entries.len();
    if sample_n >= n {
        return entries.to_vec();
    }
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut reservoir: Vec<VecEntry> = entries[..sample_n].to_vec();
    for (i, &e) in entries.iter().enumerate().skip(sample_n) {
        let j = rng.random_range(0..=i);
        if j < sample_n {
            reservoir[j] = e;
        }
    }
    reservoir
}
