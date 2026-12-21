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
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use izzydb::config::{NodeId, RowId, TreeConfig};
use izzydb::error::{Result, TreeError};
use izzydb::kmeans::balanced_two_means;
use izzydb::metric::{cluster_distance, compute_mean_centroid};
use izzydb::node::AnnMeta;
use izzydb::search::route_to_leaf_with;

use super::skeleton::*;
use super::{AssignedLeaf, BuiltTree, VecEntry, read_vector_at};
use crate::common::parquet_reader::MappedFile;
use crate::map_io;

const META_BYTES: usize = 20;
const BLOCK_BYTES: usize = 64 << 20;
const PARTITION_READ_BUF: usize = 8 << 20;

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

#[inline]
fn vec_ref(vectors: &[u8], rec_idx: u32, dim: usize) -> &[f32] {
    let start = (rec_idx as usize) * dim * 4;
    let slice = &vectors[start..start + dim * 4];
    bytemuck::cast_slice(slice)
}

fn empty_built_tree(dim: usize, metric: izzydb::config::DistanceMetric, rabitq_seed: u64) -> BuiltTree {
    BuiltTree {
        meta: AnnMeta {
            root_id: 1,
            root_level: 0,
            next_node_id: 2,
            dim: dim as u32,
            metric,
            num_vectors: 0,
            rabitq_seed,
            rabitq_bits: 1,
            stale_rows: 0,
            vacuum_epoch: 0,
            vacuum_cursor: 0,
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

    let doc_file = File::open(doc_ids_by_row_path).map_err(map_io)?;
    for leaf in &tree.leaves {
        for entry in &leaf.entries {
            let off = (entry.vec_idx as usize) * vec_bytes;
            vec_out.write_all(&vectors[off..off + vec_bytes]).map_err(map_io)?;
            let mut doc_buf = [0u8; 8];
            doc_file
                .read_exact_at(&mut doc_buf, (entry.vec_idx as u64) * 8)
                .map_err(map_io)?;
            doc_out.write_all(&doc_buf).map_err(map_io)?;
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
        return Ok(empty_built_tree(config.dim, config.metric, rabitq_seed));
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
    vectors: &[u8],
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

#[allow(clippy::too_many_arguments)]
fn repair_partition_leaves(
    initial: Vec<(Option<usize>, Vec<WorkEntry>)>,
    vectors: &[u8],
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
        if leaves[lid].alive
            && (leaves[lid].entries.len() < min_leaf || leaves[lid].entries.len() > max_leaf)
        {
            return Err(TreeError::InvariantViolation(format!(
                "partitioned tree build produced illegal leaf size {}",
                leaves[lid].entries.len()
            )));
        }
    }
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
        rabitq_bits: 1,
        stale_rows: 0,
        vacuum_epoch: 0,
        vacuum_cursor: 0,
    };
    let route_cache = tree.build_routing_cache(dim, metric);

    // Group whole level-1 parent subtrees into partitions so leaf merges stay
    // inside one partition.
    let record_size = META_BYTES + vec_bytes;
    let target_bytes = if memory_budget_bytes < (64 << 20) {
        (memory_budget_bytes / 4).max(4096)
    } else {
        memory_budget_bytes.clamp(2 << 30, 16 << 30)
    };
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
    let writer_buf = if memory_budget_bytes < (64 << 20) {
        256 << 10
    } else {
        4 << 20
    };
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
    let mut leaf_vec_buf: Vec<u8> = Vec::new();
    let mut leaf_doc_buf: Vec<u8> = Vec::new();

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
        let mut vectors: Vec<u8> = Vec::with_capacity(count * vec_bytes);
        {
            let file = File::open(part_path).map_err(map_io)?;
            let mut reader = BufReader::with_capacity(PARTITION_READ_BUF, file);
            let chunk_records = (PARTITION_READ_BUF / record_size).max(1);
            let mut buf = vec![0u8; chunk_records * record_size];
            let mut remaining = count;
            while remaining > 0 {
                let take = remaining.min(chunk_records);
                reader
                    .read_exact(&mut buf[..take * record_size])
                    .map_err(map_io)?;
                for r in 0..take {
                    let rec = &buf[r * record_size..(r + 1) * record_size];
                    let leaf_idx = u32::from_le_bytes(rec[0..4].try_into().unwrap());
                    let doc_order = u32::from_le_bytes(rec[4..8].try_into().unwrap());
                    let staged_row = u32::from_le_bytes(rec[8..12].try_into().unwrap());
                    let doc_id = u64::from_le_bytes(rec[12..20].try_into().unwrap());
                    metas.push(RecMeta {
                        leaf_idx,
                        doc_order,
                        staged_row,
                        doc_id,
                    });
                    vectors.extend_from_slice(&rec[META_BYTES..]);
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

        for mut leaf in leaves {
            if !leaf.alive || leaf.entries.is_empty() {
                continue;
            }
            leaf.entries.sort_unstable_by_key(|e| e.doc_order);
            leaf_vec_buf.clear();
            leaf_doc_buf.clear();
            leaf_vec_buf.reserve(leaf.entries.len() * vec_bytes);
            leaf_doc_buf.reserve(leaf.entries.len() * 8);
            for e in &leaf.entries {
                let off = (e.rec_idx as usize) * vec_bytes;
                leaf_vec_buf.extend_from_slice(&vectors[off..off + vec_bytes]);
                leaf_doc_buf.extend_from_slice(&e.doc_id.to_le_bytes());
            }
            vec_out.write_all(&leaf_vec_buf).map_err(map_io)?;
            doc_out.write_all(&leaf_doc_buf).map_err(map_io)?;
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
                centroid: std::mem::take(&mut leaf.centroid),
                weight,
                parent: leaf.parent,
                entries: vec_entries,
                alive: true,
            });
            final_leaf_order.push(new_lid);
        }
        for &lid in leaf_list {
            leaf_local[lid as usize] = u32::MAX;
        }
        drop(vectors);
        let _ = fs::remove_file(part_path);
    }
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
    let built = tree.finalize_with_leaf_order(final_leaf_order, dim, metric, rabitq_seed, pool);

    Ok(PartitionedTreeOutput {
        tree: built,
        vectors_by_row_id_path,
        doc_ids_by_row_id_path,
    })
}
