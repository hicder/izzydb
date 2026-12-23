//! Partitioned external-scatter ANN tree construction.
//!
//! The naive builder reads vectors in leaf/cluster order, which becomes a random
//! permutation over the staged vector file once the dataset exceeds RAM. This
//! module instead streams the staged vectors sequentially once, scatters them
//! into coarse subtree partitions, repairs leaves in RAM one partition at a time,
//! and writes a dense, leaf-ordered vector + doc-id file for sequential SST
//! emission.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use izzydb::config::{NodeId, RowId, TreeConfig, VectorStorageDtype};
use izzydb::error::{Result, TreeError};
use izzydb::kmeans::balanced_two_means;
use izzydb::metric::{cluster_distance, compute_mean_centroid};
use izzydb::node::AnnMeta;
use izzydb::search::route_to_leaf_with;

use super::skeleton::*;
use super::{AssignedLeaf, BuiltTree, VecEntry, read_vector_at};
use crate::common::parquet_reader::{MappedFile, read_doc_id_at};
use crate::map_io;

const META_BYTES: usize = 20;
const META_WORDS: usize = META_BYTES / 4;
const BLOCK_BYTES: usize = 64 << 20;
const PARTITION_READ_BUF: usize = 8 << 20;
/// Upper bound on simultaneously open partition files. Adjacent partitions
/// are merged when the budget would otherwise create more than this many.
const MAX_OPEN_PARTITIONS: usize = 512;

/// Per-partition record budget derived from the caller's memory budget.
///
/// Partition payloads are roughly a quarter of the budget so the Phase 2
/// working set (vectors + metas + work entries + output buffers) stays
/// inside the configured budget at any scale, with no size cliff.
fn partition_target_bytes(memory_budget_bytes: usize) -> usize {
    (memory_budget_bytes / 4).clamp(4096, 16 << 30)
}

/// Per-writer buffer size so total scatter buffering stays bounded
/// regardless of how many partitions are open at once.
fn partition_writer_buf(memory_budget_bytes: usize, num_parts: usize) -> usize {
    let total = (memory_budget_bytes / 8).clamp(1 << 20, 64 << 20);
    (total / num_parts.max(1)).clamp(4096, 4 << 20)
}

/// Result of the partitioned ANN tree builder for one bulk import.
///
/// ```text
/// PartitionedTreeOutput {
///     tree,
///     vectors_by_row_id_path: "stage/vectors_by_row_id.bin",
///     doc_ids_by_row_id_path: "stage/doc_ids_by_row_id.bin",
/// }
/// ```
pub(crate) struct PartitionedTreeOutput {
    /// Repaired ANN tree with leaves ordered to match the dense row files below.
    pub(crate) tree: BuiltTree,
    /// Dense cluster-order raw vector bytes (`4 * dim * docs_imported` bytes).
    pub(crate) vectors_by_row_id_path: PathBuf,
    /// Dense cluster-order external document ids (`8 * docs_imported` bytes).
    pub(crate) doc_ids_by_row_id_path: PathBuf,
}

#[derive(Clone, Copy)]
struct RecMeta {
    leaf_idx: u32,
    doc_order: u32,
    staged_row: u32,
    doc_id: u64,
}

#[derive(Clone, Copy)]
struct WorkEntry {
    doc_order: u32,
    staged_row: u32,
    doc_id: u64,
    rec_idx: u32,
}

struct WorkLeaf {
    parent: Option<usize>,
    centroid: Vec<f32>,
    entries: Vec<WorkEntry>,
    alive: bool,
}

/// A repaired leaf (or an underfull residual carried into the next
/// partition) with its vectors materialized, so it can outlive the
/// per-partition vector buffer it was repaired from.
#[derive(Clone)]
struct PendingEntry {
    doc_order: u32,
    staged_row: u32,
    doc_id: u64,
    vec: Vec<f32>,
}

struct PendingLeaf {
    parent: Option<usize>,
    centroid: Vec<f32>,
    /// Sorted by `doc_order` to match the dense output order.
    entries: Vec<PendingEntry>,
}

fn work_leaf_to_pending(leaf: WorkLeaf, vectors: &[f32], dim: usize) -> PendingLeaf {
    let mut entries = leaf.entries;
    entries.sort_unstable_by_key(|e| e.doc_order);
    let entries = entries
        .into_iter()
        .map(|e| PendingEntry {
            doc_order: e.doc_order,
            staged_row: e.staged_row,
            doc_id: e.doc_id,
            vec: vec_ref(vectors, e.rec_idx, dim).to_vec(),
        })
        .collect();
    PendingLeaf {
        parent: leaf.parent,
        centroid: leaf.centroid,
        entries,
    }
}

/// Emit the repaired leaves of one partition into the dense output files.
///
/// Legal leaves flush directly from `vectors` (zero-copy). Only the last
/// legal leaf of the partition is held back: on every partition except the
/// final one it is materialized as `pending_leaf` so a later partition ending
/// with underfull carry always has a legal leaf to merge into. It flushes
/// zero-copy only on the final partition when no carry remains.
#[allow(clippy::too_many_arguments)]
fn emit_repaired_leaves(
    leaves: Vec<WorkLeaf>,
    vectors: &[f32],
    dim: usize,
    min_leaf: usize,
    is_last_partition: bool,
    carry: &mut Vec<PendingEntry>,
    pending_leaf: &mut Option<PendingLeaf>,
    vec_out: &mut impl Write,
    doc_out: &mut impl Write,
    tree: &mut SkelTree,
    final_leaf_order: &mut Vec<usize>,
) -> Result<()> {
    let mut candidate: Option<WorkLeaf> = None;
    for leaf in leaves {
        if !leaf.alive || leaf.entries.is_empty() {
            continue;
        }
        if leaf.entries.len() < min_leaf {
            carry.extend(work_leaf_to_pending(leaf, vectors, dim).entries);
            continue;
        }
        if let Some(prev) = pending_leaf.take() {
            flush_pending_leaf(
                prev,
                vec_out,
                doc_out,
                tree,
                final_leaf_order,
            )?;
        }
        if let Some(prev_cand) = candidate.take() {
            flush_work_leaf(
                prev_cand,
                vectors,
                dim,
                vec_out,
                doc_out,
                tree,
                final_leaf_order,
            )?;
        }
        candidate = Some(leaf);
    }
    if let Some(cand) = candidate.take() {
        if is_last_partition && carry.is_empty() {
            flush_work_leaf(
                cand,
                vectors,
                dim,
                vec_out,
                doc_out,
                tree,
                final_leaf_order,
            )?;
        } else {
            debug_assert!(pending_leaf.is_none());
            *pending_leaf = Some(work_leaf_to_pending(cand, vectors, dim));
        }
    }
    Ok(())
}

/// Resolve any underfull carry left after the last partition by merging it
/// into the held-back legal leaf, splitting if the combination exceeds
/// `max_leaf`. When no carry remains, flush the held-back leaf.
#[allow(clippy::too_many_arguments)]
fn finish_trailing_carry(
    carry: &mut Vec<PendingEntry>,
    pending_leaf: &mut Option<PendingLeaf>,
    dim: usize,
    metric: izzydb::config::DistanceMetric,
    min_leaf: usize,
    max_leaf: usize,
    vec_out: &mut impl Write,
    doc_out: &mut impl Write,
    tree: &mut SkelTree,
    final_leaf_order: &mut Vec<usize>,
) -> Result<()> {
    if !carry.is_empty() {
        let mut pend = pending_leaf.take().unwrap_or(PendingLeaf {
            parent: first_level1_parent(tree),
            centroid: vec![0.0; dim],
            entries: Vec::new(),
        });
        pend.entries.extend(std::mem::take(carry));
        if pend.entries.len() < min_leaf {
            return Err(TreeError::InvariantViolation(format!(
                "partitioned tree build ended with underfull leaf size {}",
                pend.entries.len()
            )));
        }
        if pend.entries.len() <= max_leaf {
            pend.entries.sort_unstable_by_key(|e| e.doc_order);
            let refs: Vec<&[f32]> = pend
                .entries
                .iter()
                .map(|e| e.vec.as_slice())
                .collect();
            pend.centroid = compute_mean_centroid(&refs, dim, metric);
            flush_pending_leaf(pend, vec_out, doc_out, tree, final_leaf_order)?;
        } else {
            let combined = pend.entries;
            let parent = pend.parent;
            let flat: Vec<f32> = combined
                .iter()
                .flat_map(|e| e.vec.iter().copied())
                .collect();
            let items: Vec<(&[f32], u64)> = combined
                .iter()
                .enumerate()
                .map(|(i, _)| (&flat[i * dim..(i + 1) * dim], 1u64))
                .collect();
            let split = balanced_two_means(&items, min_leaf, max_leaf, dim, metric);
            if split.part1.len() < min_leaf
                || split.part1.len() > max_leaf
                || split.part2.len() < min_leaf
                || split.part2.len() > max_leaf
            {
                return Err(TreeError::InvariantViolation(format!(
                    "partitioned tree build could not split residual leaf of {} entries",
                    combined.len()
                )));
            }
            for (part, centroid) in [
                (split.part1, split.centroid1),
                (split.part2, split.centroid2),
            ] {
                let mut entries: Vec<PendingEntry> =
                    part.iter().map(|&i| combined[i].clone()).collect();
                entries.sort_unstable_by_key(|e| e.doc_order);
                flush_pending_leaf(
                    PendingLeaf {
                        parent,
                        centroid,
                        entries,
                    },
                    vec_out,
                    doc_out,
                    tree,
                    final_leaf_order,
                )?;
            }
        }
    } else if let Some(pend) = pending_leaf.take() {
        flush_pending_leaf(pend, vec_out, doc_out, tree, final_leaf_order)?;
    }
    Ok(())
}

fn first_level1_parent(tree: &SkelTree) -> Option<usize> {
    tree.internals
        .iter()
        .position(|n| n.alive && n.level == 1)
}

/// Append one pending leaf to the dense output files and register it in the
/// skeleton tree under `final_leaf_order`.
fn flush_pending_leaf(
    leaf: PendingLeaf,
    vec_out: &mut impl Write,
    doc_out: &mut impl Write,
    tree: &mut SkelTree,
    final_leaf_order: &mut Vec<usize>,
) -> Result<()> {
    for e in &leaf.entries {
        vec_out
            .write_all(bytemuck::cast_slice::<f32, u8>(&e.vec))
            .map_err(map_io)?;
        doc_out
            .write_all(&e.doc_id.to_le_bytes())
            .map_err(map_io)?;
    }
    let vec_entries: Vec<VecEntry> = leaf
        .entries
        .iter()
        .map(|e| VecEntry {
            row_id: RowId::from_raw(e.doc_order as u64),
            vec_idx: e.staged_row,
        })
        .collect();
    let weight = vec_entries.len() as u64;
    let new_lid = tree.leaves.len();
    tree.leaves.push(SkelLeaf {
        centroid: leaf.centroid,
        weight,
        parent: leaf.parent,
        entries: vec_entries,
        alive: true,
    });
    final_leaf_order.push(new_lid);
    Ok(())
}

/// Flush a repaired leaf directly from the partition vector buffer without
/// materializing per-vector copies. This is the hot path for every legal
/// leaf; only underfull residuals and the single held-back leaf are
/// materialized as [`PendingLeaf`]s.
fn flush_work_leaf(
    mut leaf: WorkLeaf,
    vectors: &[f32],
    dim: usize,
    vec_out: &mut impl Write,
    doc_out: &mut impl Write,
    tree: &mut SkelTree,
    final_leaf_order: &mut Vec<usize>,
) -> Result<()> {
    leaf.entries.sort_unstable_by_key(|e| e.doc_order);
    for e in &leaf.entries {
        vec_out
            .write_all(bytemuck::cast_slice::<f32, u8>(vec_ref(
                vectors,
                e.rec_idx,
                dim,
            )))
            .map_err(map_io)?;
        doc_out
            .write_all(&e.doc_id.to_le_bytes())
            .map_err(map_io)?;
    }
    let vec_entries: Vec<VecEntry> = leaf
        .entries
        .iter()
        .map(|e| VecEntry {
            row_id: RowId::from_raw(e.doc_order as u64),
            vec_idx: e.staged_row,
        })
        .collect();
    let weight = vec_entries.len() as u64;
    let new_lid = tree.leaves.len();
    tree.leaves.push(SkelLeaf {
        centroid: leaf.centroid,
        weight,
        parent: leaf.parent,
        entries: vec_entries,
        alive: true,
    });
    final_leaf_order.push(new_lid);
    Ok(())
}

#[inline]
fn vec_ref(vectors: &[f32], rec_idx: u32, dim: usize) -> &[f32] {
    let start = (rec_idx as usize) * dim;
    &vectors[start..start + dim]
}

fn empty_built_tree(
    dim: usize,
    metric: izzydb::config::DistanceMetric,
    rabitq_seed: u64,
    rabitq_bits: u8,
    vector_dtype: VectorStorageDtype,
) -> BuiltTree {
    BuiltTree {
        meta: AnnMeta {
            root_id: 1,
            root_level: 0,
            next_node_id: 2,
            dim: dim as u32,
            metric,
            num_vectors: 0,
            rabitq_seed,
            rabitq_bits,
            stale_rows: 0,
            vacuum_epoch: 0,
            vacuum_cursor: 0,
            num_leaf_entries: 0,
            max_replicas: 1,
            vector_dtype,
        },
        routing_ref: None,
        internal_nodes: Vec::new(),
        leaves: vec![AssignedLeaf {
            leaf_id: 1,
            parent_id: None,
            centroid: vec![0.0; dim],
            entries: Vec::new(),
        }],
    }
}

#[allow(clippy::too_many_arguments)]
fn build_small_tree(
    live_rows: &[u32],
    vectors_path: &Path,
    doc_ids_by_row_path: &Path,
    vectors_by_row_id_path: &Path,
    doc_ids_by_row_id_path: &Path,
    config: &TreeConfig,
    fill_factor: f32,
    train_sample: usize,
    memory_budget_bytes: usize,
    rabitq_seed: u64,
    pool: &rayon::ThreadPool,
) -> Result<PartitionedTreeOutput> {
    let dim = config.dim;
    let vec_bytes = dim * 4;
    let mut vec_out = BufWriter::with_capacity(4 << 20, File::create(vectors_by_row_id_path).map_err(map_io)?);
    let mut doc_out = BufWriter::with_capacity(1 << 20, File::create(doc_ids_by_row_id_path).map_err(map_io)?);

    if live_rows.is_empty() {
        vec_out.flush().map_err(map_io)?;
        doc_out.flush().map_err(map_io)?;
        let _ = fs::remove_file(vectors_path);
        let tree = build_tree_and_assign_for_small(&[], &[], config, fill_factor, train_sample, memory_budget_bytes, rabitq_seed, pool)?;
        return Ok(PartitionedTreeOutput {
            tree,
            vectors_by_row_id_path: vectors_by_row_id_path.to_path_buf(),
            doc_ids_by_row_id_path: doc_ids_by_row_id_path.to_path_buf(),
        });
    }

    let mmap = MappedFile::open(vectors_path)?;
    let vectors = mmap.as_bytes();
    let entries: Vec<VecEntry> = live_rows
        .iter()
        .enumerate()
        .map(|(i, &row)| VecEntry {
            row_id: RowId::from_raw(i as u64),
            vec_idx: row,
        })
        .collect();
    let tree = build_tree_and_assign_for_small(
        &entries,
        vectors,
        config,
        fill_factor,
        train_sample,
        memory_budget_bytes,
        rabitq_seed,
        pool,
    )?;

    let doc_mmap = MappedFile::open(doc_ids_by_row_path)?;
    let doc_ids = doc_mmap.as_bytes();
    for leaf in &tree.leaves {
        for entry in &leaf.entries {
            let off = (entry.vec_idx as usize) * vec_bytes;
            vec_out.write_all(&vectors[off..off + vec_bytes]).map_err(map_io)?;
            let doc_id = read_doc_id_at(doc_ids, entry.vec_idx);
            doc_out.write_all(&doc_id.to_le_bytes()).map_err(map_io)?;
        }
    }
    vec_out.flush().map_err(map_io)?;
    doc_out.flush().map_err(map_io)?;
    drop(mmap);
    let _ = fs::remove_file(vectors_path);
    Ok(PartitionedTreeOutput {
        tree,
        vectors_by_row_id_path: vectors_by_row_id_path.to_path_buf(),
        doc_ids_by_row_id_path: doc_ids_by_row_id_path.to_path_buf(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_tree_and_assign_for_small(
    entries: &[VecEntry],
    vectors_bytes: &[u8],
    config: &TreeConfig,
    fill_factor: f32,
    train_sample: usize,
    memory_budget_bytes: usize,
    rabitq_seed: u64,
    pool: &rayon::ThreadPool,
) -> Result<BuiltTree> {
    if entries.is_empty() {
        return Ok(empty_built_tree(config.dim, config.metric, rabitq_seed, config.rabitq_bits, config.vector_storage_dtype));
    }
    super::build_tree_and_assign(
        entries,
        vectors_bytes,
        config,
        fill_factor,
        train_sample,
        memory_budget_bytes,
        rabitq_seed,
        pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn split_leaf_entries(
    parent: Option<usize>,
    entries: Vec<WorkEntry>,
    vectors: &[f32],
    dim: usize,
    metric: izzydb::config::DistanceMetric,
    min_leaf: usize,
    max_leaf: usize,
    target_leaf_size: usize,
) -> Vec<WorkLeaf> {
    let n = entries.len();
    let min_k = n.div_ceil(max_leaf);
    let max_k = (n / min_leaf).max(min_k);
    let k = n
        .div_ceil(target_leaf_size)
        .clamp(min_k, max_k)
        .max(2);
    let items: Vec<(&[f32], u64)> = entries
        .iter()
        .map(|e| (vec_ref(vectors, e.rec_idx, dim), 1u64))
        .collect();
    let groups = split_weighted_into_k(&items, k, min_leaf, max_leaf, dim, metric);
    groups
        .into_iter()
        .map(|g| {
            let mut part_entries: Vec<WorkEntry> = g.into_iter().map(|i| entries[i]).collect();
            part_entries.sort_unstable_by_key(|e| e.doc_order);
            let refs: Vec<&[f32]> = part_entries
                .iter()
                .map(|e| vec_ref(vectors, e.rec_idx, dim))
                .collect();
            let centroid = compute_mean_centroid(&refs, dim, metric);
            WorkLeaf {
                parent,
                centroid,
                entries: part_entries,
                alive: true,
            }
        })
        .collect()
}

fn nearest_sibling(
    lid: usize,
    leaves: &[WorkLeaf],
    parent_children: &[Vec<usize>],
    metric: izzydb::config::DistanceMetric,
) -> Option<usize> {
    let cent = &leaves[lid].centroid;
    if let Some(pid) = leaves[lid].parent
        && let Some(list) = parent_children.get(pid)
    {
        let best = list
            .iter()
            .copied()
            .filter(|&cid| cid != lid && leaves[cid].alive)
            .min_by(|&a, &b| {
                let da = cluster_distance(metric, cent, &leaves[a].centroid);
                let db = cluster_distance(metric, cent, &leaves[b].centroid);
                da.total_cmp(&db).then_with(|| a.cmp(&b))
            });
        if best.is_some() {
            return best;
        }
    }
    (0..leaves.len())
        .filter(|&cid| cid != lid && leaves[cid].alive)
        .min_by(|&a, &b| {
            let da = cluster_distance(metric, cent, &leaves[a].centroid);
            let db = cluster_distance(metric, cent, &leaves[b].centroid);
            da.total_cmp(&db).then_with(|| a.cmp(&b))
        })
}

/// Lloyd refinement (2 iterations) over actual partition vectors: within each
/// sibling group (same level-1 parent), reassign each entry to its nearest leaf
/// centroid, bounded so no leaf drops below `min_leaf` or exceeds `max_leaf`,
/// then recompute touched centroids. This tightens leaves whose initial routing
/// came from thin skeleton-sample centroids to the true full-data clusters.
fn lloyd_refine_partition(
    leaves: &mut [WorkLeaf],
    vectors: &[f32],
    dim: usize,
    metric: izzydb::config::DistanceMetric,
    min_leaf: usize,
    max_leaf: usize,
    pool: &rayon::ThreadPool,
) {
    use std::collections::{HashMap, HashSet};
    for _iter in 0..2 {
        let mut by_parent: HashMap<Option<usize>, Vec<usize>> = HashMap::new();
        for (i, leaf) in leaves.iter().enumerate() {
            if leaf.alive && !leaf.entries.is_empty() {
                by_parent.entry(leaf.parent).or_default().push(i);
            }
        }
        let mut changed = false;
        for (_parent, group) in by_parent {
            if group.len() < 2 {
                continue;
            }
            // Assignment phase (immutable): nearest sibling centroid per entry.
            // Parallel over the group's entries on the caller's pool. The
            // indexed collect preserves entry order, so the sequential bounded
            // apply phase below sees moves in the same order as the former
            // sequential loop and accepts the same subset.
            let mut work: Vec<(usize, WorkEntry)> = Vec::new();
            for &src in &group {
                work.extend(leaves[src].entries.iter().map(|&e| (src, e)));
            }
            let bests: Vec<Option<usize>> = pool.install(|| {
                work.par_iter()
                    .map(|&(src, entry)| {
                        let v = vec_ref(vectors, entry.rec_idx, dim);
                        let mut best = src;
                        let mut best_d = f32::INFINITY;
                        for &cand in &group {
                            let d = cluster_distance(metric, v, &leaves[cand].centroid);
                            if d < best_d {
                                best_d = d;
                                best = cand;
                            }
                        }
                        (best != src).then_some(best)
                    })
                    .collect()
            });
            let moves: Vec<(usize, WorkEntry, usize)> = work
                .into_iter()
                .zip(bests)
                .filter_map(|((src, entry), best)| best.map(|b| (src, entry, b)))
                .collect();
            if moves.is_empty() {
                continue;
            }
            // Bounded apply phase: simulated counts enforce [min_leaf, max_leaf].
            let mut counts: HashMap<usize, usize> = group
                .iter()
                .map(|&lid| (lid, leaves[lid].entries.len()))
                .collect();
            let mut accepted: Vec<(usize, WorkEntry, usize)> = Vec::new();
            for (src, entry, dst) in moves {
                if counts[&src] <= min_leaf || counts[&dst] >= max_leaf {
                    continue;
                }
                *counts.get_mut(&src).unwrap() -= 1;
                *counts.get_mut(&dst).unwrap() += 1;
                accepted.push((src, entry, dst));
            }
            if accepted.is_empty() {
                continue;
            }
            let mut removals: HashMap<usize, HashSet<u32>> = HashMap::new();
            let mut additions: HashMap<usize, Vec<WorkEntry>> = HashMap::new();
            for (src, entry, dst) in &accepted {
                removals.entry(*src).or_default().insert(entry.rec_idx);
                additions.entry(*dst).or_default().push(*entry);
            }
            let mut touched: HashSet<usize> = HashSet::new();
            for (&src, gone) in &removals {
                leaves[src].entries.retain(|e| !gone.contains(&e.rec_idx));
                touched.insert(src);
            }
            for (&dst, adds) in &additions {
                leaves[dst].entries.extend(adds.iter().copied());
                leaves[dst].entries.sort_unstable_by_key(|e| e.doc_order);
                touched.insert(dst);
            }
            for &lid in &touched {
                if leaves[lid].alive && !leaves[lid].entries.is_empty() {
                    let refs: Vec<&[f32]> = leaves[lid]
                        .entries
                        .iter()
                        .map(|e| vec_ref(vectors, e.rec_idx, dim))
                        .collect();
                    leaves[lid].centroid = compute_mean_centroid(&refs, dim, metric);
                }
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn repair_partition_leaves(
    initial: Vec<(Option<usize>, Vec<WorkEntry>)>,
    vectors: &[f32],
    dim: usize,
    metric: izzydb::config::DistanceMetric,
    min_leaf: usize,
    max_leaf: usize,
    target_leaf_size: usize,
    num_internals: usize,
    pool: &rayon::ThreadPool,
) -> Result<Vec<WorkLeaf>> {
    let split_results: Vec<Result<Vec<WorkLeaf>>> = pool.install(|| {
        initial
            .into_par_iter()
            .map(|(parent, entries)| -> Result<Vec<WorkLeaf>> {
                let n = entries.len();
                if n > max_leaf {
                    Ok(split_leaf_entries(
                        parent,
                        entries,
                        vectors,
                        dim,
                        metric,
                        min_leaf,
                        max_leaf,
                        target_leaf_size,
                    ))
                } else {
                    let refs: Vec<&[f32]> = entries
                        .iter()
                        .map(|e| vec_ref(vectors, e.rec_idx, dim))
                        .collect();
                    let centroid = compute_mean_centroid(&refs, dim, metric);
                    Ok(vec![WorkLeaf {
                        parent,
                        centroid,
                        entries,
                        alive: true,
                    }])
                }
            })
            .collect()
    });
    let mut leaves: Vec<WorkLeaf> = Vec::new();
    for r in split_results {
        leaves.extend(r?);
    }

    let mut parent_children: Vec<Vec<usize>> = vec![Vec::new(); num_internals];
    for (idx, leaf) in leaves.iter().enumerate() {
        if leaf.alive
            && let Some(pid) = leaf.parent
        {
            parent_children[pid].push(idx);
        }
    }

    for lid in 0..leaves.len() {
        if !leaves[lid].alive {
            continue;
        }
        if leaves[lid].entries.is_empty() {
            leaves[lid].alive = false;
            leaves[lid].parent = None;
            continue;
        }
        while leaves[lid].alive && leaves[lid].entries.len() < min_leaf {
            let Some(sib_id) = nearest_sibling(lid, &leaves, &parent_children, metric) else {
                break;
            };
            let mut combined = std::mem::take(&mut leaves[lid].entries);
            combined.append(&mut leaves[sib_id].entries);
            combined.sort_unstable_by_key(|e| e.doc_order);
            if combined.len() <= max_leaf {
                let refs: Vec<&[f32]> = combined
                    .iter()
                    .map(|e| vec_ref(vectors, e.rec_idx, dim))
                    .collect();
                leaves[sib_id].centroid = compute_mean_centroid(&refs, dim, metric);
                leaves[sib_id].entries = combined;
                let lid_parent = leaves[lid].parent;
                leaves[lid].alive = false;
                leaves[lid].entries.clear();
                leaves[lid].parent = None;
                if let Some(pid) = lid_parent {
                    parent_children[pid].retain(|&c| c != lid);
                }
                break;
            } else {
                let items: Vec<(&[f32], u64)> = combined
                    .iter()
                    .map(|e| (vec_ref(vectors, e.rec_idx, dim), 1u64))
                    .collect();
                let split = balanced_two_means(&items, min_leaf, max_leaf, dim, metric);
                let mut e1: Vec<WorkEntry> = split.part1.into_iter().map(|i| combined[i]).collect();
                let mut e2: Vec<WorkEntry> = split.part2.into_iter().map(|i| combined[i]).collect();
                e1.sort_unstable_by_key(|e| e.doc_order);
                e2.sort_unstable_by_key(|e| e.doc_order);
                leaves[lid].entries = e1;
                leaves[lid].centroid = split.centroid1;
                leaves[sib_id].entries = e2;
                leaves[sib_id].centroid = split.centroid2;
            }
        }
        // Underfull leaves are not an error here: a partition whose actual
        // routing landed below `min_leaf` (skewed data, sample variance)
        // yields a residual the caller carries into the next partition.
        // Oversize leaves still indicate a repair bug and must fail loudly.
        if leaves[lid].alive && leaves[lid].entries.len() > max_leaf {
            return Err(TreeError::InvariantViolation(format!(
                "partitioned tree build produced illegal leaf size {}",
                leaves[lid].entries.len()
            )));
        }
    }
    // Tighten centroids/assignments against the actual partition vectors.
    lloyd_refine_partition(&mut leaves, vectors, dim, metric, min_leaf, max_leaf, pool);
    Ok(leaves)
}

/// Build the ANN tree by external scattering vectors into partition files and
/// repairing leaves in RAM, then writing dense leaf-ordered vectors and doc ids.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tree_partitioned(
    live_rows: &[u32],
    vectors_path: &Path,
    doc_ids_by_row_path: &Path,
    stage_dir: &Path,
    config: &TreeConfig,
    fill_factor: f32,
    train_sample: usize,
    memory_budget_bytes: usize,
    rabitq_seed: u64,
    pool: &rayon::ThreadPool,
) -> Result<PartitionedTreeOutput> {
    let dim = config.dim;
    let metric = config.metric;
    let vec_bytes = dim * 4;
    let n = live_rows.len();
    let vectors_by_row_id_path = stage_dir.join("vectors_by_row_id.bin");
    let doc_ids_by_row_id_path = stage_dir.join("doc_ids_by_row_id.bin");

    if n <= config.max_leaf_size {
        return build_small_tree(
            live_rows,
            vectors_path,
            doc_ids_by_row_path,
            &vectors_by_row_id_path,
            &doc_ids_by_row_id_path,
            config,
            fill_factor,
            train_sample,
            memory_budget_bytes,
            rabitq_seed,
            pool,
        );
    }

    let target_leaf_size = ((fill_factor * config.max_leaf_size as f32).round() as usize)
        .clamp(config.min_leaf_size, config.max_leaf_size);

    let vectors_mmap = MappedFile::open(vectors_path)?;
    let vectors_mmap_bytes = vectors_mmap.as_bytes();
    let total_rows = vectors_mmap_bytes.len() / vec_bytes;
    if total_rows > u32::MAX as usize {
        return Err(TreeError::InvalidConfig(
            "bulk import exceeds u32 staging row capacity".into(),
        ));
    }

    // Sample vectors uniformly from the live rows, matching the existing
    // reservoir-sampling behavior.
    let max_sample_by_mem = (memory_budget_bytes / 2)
        .max(16 * 1024 * 1024)
        / (dim * 4).max(4);
    let sample_cap = train_sample
        .max(config.max_leaf_size * 4)
        .max(2_000_000usize.min(n))
        .min(max_sample_by_mem)
        .max(2);
    let sample_n = n.min(sample_cap);
    let sample_rows: Vec<u32> = if sample_n >= n {
        live_rows.to_vec()
    } else {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(rabitq_seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut reservoir: Vec<u32> = live_rows[..sample_n].to_vec();
        for (i, &row) in live_rows.iter().enumerate().skip(sample_n) {
            let j = rng.random_range(0..=i);
            if j < sample_n {
                reservoir[j] = row;
            }
        }
        reservoir
    };
    let sample_refs: Vec<&[f32]> = sample_rows
        .iter()
        .map(|&row| read_vector_at(vectors_mmap_bytes, row, dim))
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
    drop(sample_refs);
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

    // Group whole level-1 parent subtrees into partitions so leaf merges stay
    // inside one partition.
    let record_size = META_BYTES + vec_bytes;
    let target_bytes = partition_target_bytes(memory_budget_bytes);
    let target_records = (target_bytes as u64 / record_size as u64).max(1);
    let level1_nodes: Vec<usize> = (0..tree.internals.len())
        .filter(|&i| tree.internals[i].level == 1 && tree.internals[i].alive)
        .collect();
    let mut partitions: Vec<Vec<u32>> = Vec::new();
    let mut cur_leaves: Vec<u32> = Vec::new();
    let mut cur_weight: u64 = 0;
    for &pid in &level1_nodes {
        let children = &tree.internals[pid].children;
        let parent_weight: u64 = children
            .iter()
            .map(|&lid| tree.leaves[lid].weight.max(1))
            .sum();
        if !cur_leaves.is_empty() && cur_weight + parent_weight > target_records {
            partitions.push(std::mem::take(&mut cur_leaves));
            cur_weight = 0;
        }
        cur_leaves.extend(children.iter().map(|&lid| lid as u32));
        cur_weight += parent_weight;
    }
    if !cur_leaves.is_empty() {
        partitions.push(cur_leaves);
    }
    if partitions.is_empty() {
        return Err(TreeError::CorruptedData(
            "partitioned tree build found no leaf partitions".into(),
        ));
    }
    // Bound simultaneously open partition files (and their buffers) by
    // merging adjacent partitions; whole subtrees stay together.
    while partitions.len() > MAX_OPEN_PARTITIONS {
        let mut merged: Vec<Vec<u32>> = Vec::with_capacity(partitions.len().div_ceil(2));
        let mut it = partitions.into_iter();
        while let Some(first) = it.next() {
            let mut combined = first;
            if let Some(second) = it.next() {
                combined.extend(second);
            }
            merged.push(combined);
        }
        partitions = merged;
    }
    let num_skel_leaves = tree.leaves.len();
    let mut leaf_partition = vec![0u32; num_skel_leaves];
    for (p_idx, leaves_p) in partitions.iter().enumerate() {
        for &lid in leaves_p {
            leaf_partition[lid as usize] = p_idx as u32;
        }
    }
    let num_parts = partitions.len();

    // Invert rows_by_doc_id: staged_row -> doc_order (index in sorted doc-id
    // order). Live rows map exactly to a doc_order.
    let inverse: Vec<u32> = {
        let mut inv = vec![u32::MAX; total_rows];
        for (doc_order, &staged_row) in live_rows.iter().enumerate() {
            inv[staged_row as usize] = doc_order as u32;
        }
        inv
    };
    drop(vectors_mmap);

    let part_paths: Vec<PathBuf> = (0..num_parts)
        .map(|p| stage_dir.join(format!("part_{p:05}.bin")))
        .collect();
    let writer_buf = partition_writer_buf(memory_budget_bytes, num_parts);
    let mut writers: Vec<BufWriter<File>> = Vec::with_capacity(num_parts);
    for path in &part_paths {
        writers.push(BufWriter::with_capacity(
            writer_buf,
            File::create(path).map_err(map_io)?,
        ));
    }

    // Phase 1: sequential vector scan + route + scatter records to partitions.
    let mut vectors_file = File::open(vectors_path).map_err(map_io)?;
    let mut doc_ids_file = File::open(doc_ids_by_row_path).map_err(map_io)?;
    let block_rows = (BLOCK_BYTES / vec_bytes).max(1);
    let mut vec_block = vec![0u32; block_rows * dim];
    let mut doc_block = vec![0u8; block_rows * 8];
    let mut record_buf = vec![0u8; record_size];
    let mut base = 0usize;
    while base < total_rows {
        let rows = (total_rows - base).min(block_rows);
        vectors_file
            .read_exact(&mut bytemuck::cast_slice_mut::<u32, u8>(&mut vec_block)[..rows * vec_bytes])
            .map_err(map_io)?;
        doc_ids_file
            .read_exact(&mut doc_block[..rows * 8])
            .map_err(map_io)?;
        let leaf_ids: Vec<u32> = pool.install(|| {
            (0..rows)
                .into_par_iter()
                .map(|i| -> Result<u32> {
                    let global_row = base + i;
                    if inverse[global_row] == u32::MAX {
                        return Ok(u32::MAX);
                    }
                    let v = bytemuck::cast_slice::<u32, f32>(
                        &vec_block[i * dim..(i + 1) * dim],
                    );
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
                    Ok(lid as u32)
                })
                .collect::<Result<Vec<u32>>>()
        })?;
        for i in 0..rows {
            let doc_order = inverse[base + i];
            if doc_order == u32::MAX {
                continue;
            }
            let lid = leaf_ids[i];
            if lid == u32::MAX {
                continue;
            }
            let part = leaf_partition[lid as usize] as usize;
            let staged_row = (base + i) as u32;
            let doc_id = u64::from_le_bytes(
                doc_block[i * 8..(i + 1) * 8]
                    .try_into()
                    .expect("8-byte doc id"),
            );
            record_buf[0..4].copy_from_slice(&lid.to_le_bytes());
            record_buf[4..8].copy_from_slice(&doc_order.to_le_bytes());
            record_buf[8..12].copy_from_slice(&staged_row.to_le_bytes());
            record_buf[12..20].copy_from_slice(&doc_id.to_le_bytes());
            let row_vec = bytemuck::cast_slice::<u32, u8>(&vec_block[i * dim..(i + 1) * dim]);
            record_buf[META_BYTES..].copy_from_slice(row_vec);
            writers[part].write_all(&record_buf).map_err(map_io)?;
        }
        base += rows;
    }
    drop(route_cache);
    for w in &mut writers {
        w.flush().map_err(map_io)?;
    }
    drop(writers);
    drop(vectors_file);
    drop(doc_ids_file);
    drop(inverse);
    drop(vec_block);
    drop(doc_block);
    drop(record_buf);
    // The staged vector file is now fully represented in partition files.
    let _ = fs::remove_file(vectors_path);

    // Phase 2: repair leaves partition-by-partition in RAM and write dense
    // leaf-ordered vectors + doc ids.
    let mut vec_out = BufWriter::with_capacity(
        8 << 20,
        File::create(&vectors_by_row_id_path).map_err(map_io)?,
    );
    let mut doc_out = BufWriter::with_capacity(
        4 << 20,
        File::create(&doc_ids_by_row_id_path).map_err(map_io)?,
    );
    let num_internals = tree.internals.len();
    let mut leaf_local = vec![u32::MAX; num_skel_leaves];
    let mut final_leaf_order: Vec<usize> = Vec::new();
    // Underfull residual entries (< min_leaf_size) carried into the next
    // partition, and the most recent legal leaf, held back one step so a
    // final residual can still merge into it.
    let mut carry: Vec<PendingEntry> = Vec::new();
    let mut pending_leaf: Option<PendingLeaf> = None;

    for p_idx in 0..num_parts {
        let part_path = &part_paths[p_idx];
        let part_len = fs::metadata(part_path).map_err(map_io)?.len() as usize;
        if !part_len.is_multiple_of(record_size) {
            return Err(TreeError::CorruptedData(format!(
                "partition file {} length {} not a multiple of record size {}",
                part_path.display(),
                part_len,
                record_size
            )));
        }
        let count = part_len / record_size;
        let mut metas: Vec<RecMeta> = Vec::with_capacity(count);
        // Vectors live in an `f32` buffer so slicing them never needs an
        // unaligned cast from a `u8` buffer.
        let mut vectors: Vec<f32> = Vec::with_capacity(count * dim);
        {
            let file = File::open(part_path).map_err(map_io)?;
            let mut reader = BufReader::with_capacity(PARTITION_READ_BUF, file);
            let chunk_records = (PARTITION_READ_BUF / record_size).max(1);
            let record_words = record_size / 4;
            let mut buf = vec![0.0f32; chunk_records * record_words];
            let mut remaining = count;
            while remaining > 0 {
                let take = remaining.min(chunk_records);
                reader
                    .read_exact(&mut bytemuck::cast_slice_mut::<f32, u8>(&mut buf)
                        [..take * record_size])
                    .map_err(map_io)?;
                for r in 0..take {
                    let words = &buf[r * record_words..(r + 1) * record_words];
                    let meta: &[u32] = bytemuck::cast_slice::<f32, u32>(&words[..META_WORDS]);
                    let doc_id = (meta[3] as u64) | ((meta[4] as u64) << 32);
                    metas.push(RecMeta {
                        leaf_idx: meta[0],
                        doc_order: meta[1],
                        staged_row: meta[2],
                        doc_id,
                    });
                    vectors.extend_from_slice(&words[META_WORDS..]);
                }
                remaining -= take;
            }
        }

        let leaf_list = &partitions[p_idx];
        for (pos, &lid) in leaf_list.iter().enumerate() {
            leaf_local[lid as usize] = pos as u32;
        }
        let mut groups: Vec<Vec<u32>> = vec![Vec::new(); leaf_list.len()];
        for (ri, meta) in metas.iter().enumerate() {
            let pos = leaf_local[meta.leaf_idx as usize];
            if pos == u32::MAX {
                return Err(TreeError::CorruptedData(format!(
                    "partition {} record has unknown leaf {}",
                    p_idx, meta.leaf_idx
                )));
            }
            groups[pos as usize].push(ri as u32);
        }
        for g in &mut groups {
            g.sort_unstable_by_key(|&ri| metas[ri as usize].doc_order);
        }
        let mut initial: Vec<(Option<usize>, Vec<WorkEntry>)> = Vec::new();
        for (g_idx, recs) in groups.into_iter().enumerate() {
            if recs.is_empty() {
                continue;
            }
            let skel_lid = leaf_list[g_idx] as usize;
            let parent = tree.leaves[skel_lid].parent;
            let entries: Vec<WorkEntry> = recs
                .into_iter()
                .map(|ri| {
                    let m = &metas[ri as usize];
                    WorkEntry {
                        doc_order: m.doc_order,
                        staged_row: m.staged_row,
                        doc_id: m.doc_id,
                        rec_idx: ri,
                    }
                })
                .collect();
            initial.push((parent, entries));
        }
        drop(metas);

        if !carry.is_empty() {
            let carry_parent = initial
                .first()
                .and_then(|(p, _)| *p)
                .or_else(|| {
                    leaf_list
                        .first()
                        .and_then(|&lid| tree.leaves[lid as usize].parent)
                })
                .or_else(|| first_level1_parent(&tree));
            let carry_start = (vectors.len() / dim) as u32;
            let carry_entries: Vec<WorkEntry> = carry
                .iter()
                .enumerate()
                .map(|(i, e)| WorkEntry {
                    doc_order: e.doc_order,
                    staged_row: e.staged_row,
                    doc_id: e.doc_id,
                    rec_idx: carry_start + i as u32,
                })
                .collect();
            for e in &carry {
                vectors.extend_from_slice(&e.vec);
            }
            carry.clear();
            initial.push((carry_parent, carry_entries));
        }

        let leaves = repair_partition_leaves(
            initial,
            &vectors,
            dim,
            metric,
            config.min_leaf_size,
            config.max_leaf_size,
            target_leaf_size,
            num_internals,
            pool,
        )?;

        emit_repaired_leaves(
            leaves,
            &vectors,
            dim,
            config.min_leaf_size,
            p_idx + 1 == num_parts,
            &mut carry,
            &mut pending_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )?;
        for &lid in leaf_list {
            leaf_local[lid as usize] = u32::MAX;
        }
        drop(vectors);
        let _ = fs::remove_file(part_path);
    }

    finish_trailing_carry(
        &mut carry,
        &mut pending_leaf,
        dim,
        metric,
        config.min_leaf_size,
        config.max_leaf_size,
        &mut vec_out,
        &mut doc_out,
        &mut tree,
        &mut final_leaf_order,
    )?;
    vec_out.flush().map_err(map_io)?;
    doc_out.flush().map_err(map_io)?;
    drop(vec_out);
    drop(doc_out);

    // Rebuild level-1 internal children to reference the new repaired leaves.
    for node in &mut tree.internals {
        if node.level == 1 {
            node.children.clear();
        }
    }
    for &lid in &final_leaf_order {
        let pid = tree.leaves[lid].parent.ok_or_else(|| {
            TreeError::CorruptedData("repaired leaf missing parent internal node".into())
        })?;
        tree.internals[pid].children.push(lid);
    }
    tree.repair_internals(config)?;
    let built = tree.finalize_with_leaf_order(final_leaf_order, dim, metric, rabitq_seed, config.rabitq_bits, config.vector_storage_dtype, pool);

    Ok(PartitionedTreeOutput {
        tree: built,
        vectors_by_row_id_path,
        doc_ids_by_row_id_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_target_bytes_scales_without_cliff() {
        assert_eq!(partition_target_bytes(0), 4096);
        // Just below and at the old 64 MiB threshold the target must be
        // continuous and proportional, never jumping to gigabytes.
        let below = partition_target_bytes((64 << 20) - 1);
        let at = partition_target_bytes(64 << 20);
        assert!(below <= at, "{below} <= {at}");
        assert_eq!(at, 16 << 20);
        assert_eq!(partition_target_bytes(2 << 30), 512 << 20);
        assert_eq!(partition_target_bytes(usize::MAX), 16 << 30);
    }

    #[test]
    fn partition_writer_buf_total_stays_bounded() {
        let budget = 64 << 20;
        let one = partition_writer_buf(budget, 1);
        let many = partition_writer_buf(budget, MAX_OPEN_PARTITIONS);
        assert!(many < one);
        assert!(many * MAX_OPEN_PARTITIONS <= (budget / 8).max(1 << 20));
    }

    #[test]
    fn repair_partition_leaves_returns_underfull_leaf_for_carry() {
        let dim = 2;
        let vectors: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5];
        let entries: Vec<WorkEntry> = (0..5)
            .map(|i| WorkEntry {
                doc_order: i,
                staged_row: i,
                doc_id: i as u64,
                rec_idx: i,
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        let leaves = repair_partition_leaves(
            vec![(Some(0), entries)],
            &vectors,
            dim,
            izzydb::config::DistanceMetric::L2Squared,
            32,
            160,
            128,
            1,
            &pool,
        )
        .unwrap();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].entries.len(), 5);
    }

    fn single_internal_tree(dim: usize) -> SkelTree {
        SkelTree {
            leaves: Vec::new(),
            internals: vec![SkelInternal {
                level: 1,
                parent: None,
                children: Vec::new(),
                subtree_count: 0,
                centroid: vec![0.0; dim],
                alive: true,
            }],
            root_idx: 0,
            root_level: 1,
        }
    }

    fn work_leaf(
        parent: usize,
        entries: Vec<(u32, u64)>,
        rec_start: u32,
        centroid: Vec<f32>,
    ) -> WorkLeaf {
        let entries = entries
            .into_iter()
            .enumerate()
            .map(|(i, (doc_order, doc_id))| WorkEntry {
                doc_order,
                staged_row: doc_order,
                doc_id,
                rec_idx: rec_start + i as u32,
            })
            .collect();
        WorkLeaf {
            parent: Some(parent),
            centroid,
            entries,
            alive: true,
        }
    }

    #[test]
    fn trailing_underfull_partition_merges_into_held_leaf() {
        let dim = 2;
        let metric = izzydb::config::DistanceMetric::L2Squared;
        let (min_leaf, max_leaf) = (4, 12);
        let mut tree = single_internal_tree(dim);
        let mut vec_out = Vec::new();
        let mut doc_out = Vec::new();
        let mut final_leaf_order = Vec::new();
        let mut carry: Vec<PendingEntry> = Vec::new();
        let mut pending_leaf: Option<PendingLeaf> = None;

        // Non-final partition with one legal leaf and no carry: the leaf must
        // be held back as `pending_leaf`, not flushed.
        let vectors0: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let leaf0 = work_leaf(
            0,
            vec![(0, 0), (1, 1), (2, 2), (3, 3)],
            0,
            vec![0.5, 0.5],
        );
        emit_repaired_leaves(
            vec![leaf0],
            &vectors0,
            dim,
            min_leaf,
            false,
            &mut carry,
            &mut pending_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();
        assert!(final_leaf_order.is_empty());
        assert!(carry.is_empty());
        assert_eq!(pending_leaf.as_ref().map(|p| p.entries.len()), Some(4));

        // Final partition containing only an underfull leaf (2 entries): it
        // becomes carry and merges into the held leaf.
        let vectors1: Vec<f32> = vec![2.0, 0.0, 3.0, 0.0];
        let leaf1 = work_leaf(0, vec![(10, 10), (11, 11)], 0, vec![2.5, 0.0]);
        emit_repaired_leaves(
            vec![leaf1],
            &vectors1,
            dim,
            min_leaf,
            true,
            &mut carry,
            &mut pending_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();
        assert_eq!(carry.len(), 2);
        assert!(pending_leaf.is_some());

        finish_trailing_carry(
            &mut carry,
            &mut pending_leaf,
            dim,
            metric,
            min_leaf,
            max_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();

        assert!(carry.is_empty());
        assert!(pending_leaf.is_none());
        assert_eq!(final_leaf_order.len(), 1);
        assert_eq!(tree.leaves.len(), 1);
        assert_eq!(tree.leaves[0].entries.len(), 6);
        assert_eq!(doc_out.len(), 6 * 8);
        assert_eq!(vec_out.len(), 6 * dim * 4);
        let orders: Vec<u64> = tree.leaves[0]
            .entries
            .iter()
            .map(|e| e.row_id.raw())
            .collect();
        assert_eq!(orders, vec![0, 1, 2, 3, 10, 11]);
    }

    #[test]
    fn final_partition_without_carry_flushes_held_and_candidate() {
        let dim = 2;
        let (min_leaf, max_leaf) = (4, 12);
        let mut tree = single_internal_tree(dim);
        let mut vec_out = Vec::new();
        let mut doc_out = Vec::new();
        let mut final_leaf_order = Vec::new();
        let mut carry: Vec<PendingEntry> = Vec::new();
        let mut pending_leaf: Option<PendingLeaf> = None;

        let vectors0: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let leaf0 = work_leaf(
            0,
            vec![(0, 0), (1, 1), (2, 2), (3, 3)],
            0,
            vec![0.5, 0.5],
        );
        emit_repaired_leaves(
            vec![leaf0],
            &vectors0,
            dim,
            min_leaf,
            false,
            &mut carry,
            &mut pending_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();

        let vectors1: Vec<f32> = vec![2.0, 0.0, 3.0, 0.0, 2.0, 2.0, 3.0, 3.0];
        let leaf1 = work_leaf(
            0,
            vec![(10, 10), (11, 11), (12, 12), (13, 13)],
            0,
            vec![2.5, 1.5],
        );
        emit_repaired_leaves(
            vec![leaf1],
            &vectors1,
            dim,
            min_leaf,
            true,
            &mut carry,
            &mut pending_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();
        assert!(carry.is_empty());
        assert!(pending_leaf.is_none());
        assert_eq!(final_leaf_order.len(), 2);
        assert_eq!(tree.leaves.len(), 2);
        assert_eq!(doc_out.len(), 8 * 8);
        assert_eq!(vec_out.len(), 8 * dim * 4);

        finish_trailing_carry(
            &mut carry,
            &mut pending_leaf,
            dim,
            izzydb::config::DistanceMetric::L2Squared,
            min_leaf,
            max_leaf,
            &mut vec_out,
            &mut doc_out,
            &mut tree,
            &mut final_leaf_order,
        )
        .unwrap();
        assert_eq!(final_leaf_order.len(), 2);
        assert_eq!(doc_out.len(), 8 * 8);
    }
}
