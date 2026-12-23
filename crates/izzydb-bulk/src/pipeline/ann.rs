//! ANN leaf SST emission.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use izzydb::codec::RowView;
use izzydb::error::Result;
use izzydb::node::PackedLeafNode;
use izzydb::rabitq::RabitqQuantizer;
use izzydb::schema::CollectionSchema;
use izzydb::leaf_attrs::{LeafAttrBlockBuilder, LeafAttrSpec, LeafAttrView, NodeSummary};
use izzydb::storage::{
    CF_LEAF_ENTRIES, CF_NODE_SUMMARIES, cf_options_for, default_sst_block_cache, node_key,
};

use crate::common::parquet_reader::{MappedFile, decode_staged_doc};
use crate::common::sorter::ExternalSorter;
use crate::common::sst::{SstFileInfo, SstSink};
use super::items::read_doc_bytes;
use crate::tree_builder::{
    BuiltTree, ReplicaSortItem, VecEntry, read_vector_at, replica_selection_enabled,
    secondary_replica_targets,
};

/// Number of leaves packed and encoded per parallel batch during replica-mode
/// `cf_leaf_entries` emission.
const LEAF_PACK_BATCH: usize = 128;

/// Encoded leaf value bytes plus an optional `(leaf_id, summary)` for its attr block.
type EncodedLeaf = (Vec<u8>, Option<(u32, NodeSummary)>);

/// One leaf's merged primary + replica entries queued for parallel packing.
struct LeafPackJob<'a> {
    /// Leaf node id (key in `cf_leaf_entries`).
    leaf_id: izzydb::config::NodeId,
    /// Parent internal node id.
    parent_id: Option<izzydb::config::NodeId>,
    /// Leaf centroid (borrowed from the built tree).
    centroid: &'a [f32],
    /// Primary entries followed by merged, deduplicated replica entries.
    entries: Vec<VecEntry>,
}

/// Pack and encode a batch of leaves in parallel on `pool`, then append them to
/// `sink` in batch order so the emitted stream stays deterministic.
#[allow(clippy::too_many_arguments)]
fn flush_leaf_pack_batch<'v, R: Fn(&VecEntry) -> &'v [f32] + Sync>(
    batch: &mut Vec<LeafPackJob<'_>>,
    sink: &mut SstSink<'_>,
    summaries: &mut HashMap<izzydb::config::NodeId, NodeSummary>,
    dim: usize,
    quantizer: &RabitqQuantizer,
    specs: &[LeafAttrSpec],
    docs_idx_mmap: &[u8],
    docs_shards: &[MappedFile],
    read_entry_vec: &R,
    rabitq_bits: u8,
    pool: &rayon::ThreadPool,
) -> Result<()> {
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let encoded: Vec<Result<EncodedLeaf>> = pool.install(|| {
        batch
            .par_iter()
            .map_init(
                izzydb::rabitq::EncodeScratch::default,
                |scratch, job| -> Result<EncodedLeaf> {
                    let (packed, summary) = pack_leaf(
                        job.leaf_id,
                        job.parent_id,
                        job.centroid,
                        &job.entries,
                        dim,
                        quantizer,
                        scratch,
                        specs,
                        docs_idx_mmap,
                        docs_shards,
                        read_entry_vec,
                        rabitq_bits,
                    )?;
                    Ok((packed.encode(dim, padded_dim, rabitq_words), summary))
                },
            )
            .collect()
    });
    for (job, item) in batch.iter().zip(encoded) {
        let (bytes, summary) = item?;
        if let Some((id, sum)) = summary {
            summaries.insert(id, sum);
        }
        sink.put(&node_key(job.leaf_id), &bytes)?;
    }
    batch.clear();
    Ok(())
}

/// SST files emitted for leaves and node summaries.
///
/// ```text
/// LeafEmitOutput { leaf_ssts, summary_ssts }
/// ```
pub(super) struct LeafEmitOutput {
    /// `cf_leaf_entries` SST parts.
    pub leaf_ssts: Vec<SstFileInfo>,
    /// `cf_node_summaries` SST parts.
    pub summary_ssts: Vec<SstFileInfo>,
}

fn leaf_attr_specs(schema: &CollectionSchema) -> Vec<LeafAttrSpec> {
    schema
        .entries()
        .iter()
        .filter(|e| {
            e.filterable
                && LeafAttrSpec::is_supported(e.attr_type)
        })
        .map(|e| LeafAttrSpec {
            attr_id: e.id,
            attr_type: e.attr_type,
        })
        .collect()
}

/// Encode one leaf (primaries, plus any merged replicas) and its attr summary.
///
/// `read_entry_vec` resolves an entry (primary or replica, which carries the
/// source entry's staged `vec_idx`) to its staged vector.
#[allow(clippy::too_many_arguments)]
fn pack_leaf<'v, R: Fn(&VecEntry) -> &'v [f32]>(
    leaf_id: izzydb::config::NodeId,
    parent_id: Option<izzydb::config::NodeId>,
    centroid: &[f32],
    entries: &[VecEntry],
    dim: usize,
    quantizer: &RabitqQuantizer,
    scratch: &mut izzydb::rabitq::EncodeScratch,
    specs: &[LeafAttrSpec],
    docs_idx_mmap: &[u8],
    docs_shards: &[MappedFile],
    read_entry_vec: &R,
    rabitq_bits: u8,
) -> Result<(PackedLeafNode, Option<(u32, NodeSummary)>)> {
    let mut row_ids = Vec::with_capacity(entries.len());
    let mut flat_vecs = Vec::with_capacity(entries.len() * dim);
    for entry in entries {
        row_ids.push(entry.row_id);
        flat_vecs.extend_from_slice(read_entry_vec(entry));
    }
    let mut packed = PackedLeafNode::from_entries(
        parent_id,
        centroid.to_vec(),
        &row_ids,
        &flat_vecs,
        quantizer,
        dim,
        scratch,
        rabitq_bits,
    );
    let summary = if !specs.is_empty() {
        let slot_cap = entries.len();
        let mut builder = LeafAttrBlockBuilder::new(specs, slot_cap);
        for (slot, entry) in entries.iter().enumerate() {
            let staged_bytes = read_doc_bytes(docs_idx_mmap, docs_shards, entry.vec_idx);
            let inline_bytes = decode_staged_doc(staged_bytes);
            let view = RowView::parse(inline_bytes)?;
            builder.set_from_row_view(slot, &view)?;
        }
        let block = builder.finish();
        let bytes = block.encode();
        let view = LeafAttrView::parse(&bytes)?;
        let summary = NodeSummary::from_leaf(&view, slot_cap as u32);
        packed.attr_block = bytes;
        Some((leaf_id, summary))
    } else {
        None
    };
    Ok((packed, summary))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_ann_leaf_ssts(
    bundle_dir: &Path,
    tree: &mut BuiltTree,
    config: &izzydb::config::TreeConfig,
    dim: usize,
    quantizer: &RabitqQuantizer,
    vectors_mmap: &[u8],
    dense_vectors: Option<&[u8]>,
    seal_rows: usize,
    docs_idx_mmap: &[u8],
    docs_shards: &[MappedFile],
    schema: &CollectionSchema,
    target_sst_bytes: u64,
    memory_budget_bytes: usize,
    pool: &rayon::ThreadPool,
) -> Result<LeafEmitOutput> {
    let read_entry_vec = |entry: &VecEntry| -> &[f32] {
        if let Some(dense) = dense_vectors {
            let ord = (entry.row_id.seg() as usize) * seal_rows + entry.row_id.local() as usize;
            read_vector_at(dense, ord as u32, dim)
        } else {
            read_vector_at(vectors_mmap, entry.vec_idx, dim)
        }
    };

    let block_cache = default_sst_block_cache();
    let leaf_opts = cf_options_for(CF_LEAF_ENTRIES, &block_cache)?;
    let padded_dim = quantizer.padded_dim();
    let rabitq_words = quantizer.num_words();
    let specs = leaf_attr_specs(schema);
    let num_workers = pool.current_num_threads().min(tree.leaves.len()).max(1);

    tree.meta.max_replicas = config.max_replicas;
    let mut summaries: HashMap<u32, NodeSummary> = HashMap::new();
    let mut leaf_ssts: Vec<SstFileInfo> = Vec::new();

    if replica_selection_enabled(config, tree) {
        // Parallel selection over primaries, spilling (leaf_id, row_id, vec_idx)
        // replica records through the external sorter; emission merge-joins the
        // sorted stream with primaries leaf-by-leaf (bounded RAM, no clone-all).
        let tree_ref: &BuiltTree = tree;
        let sorter = ExternalSorter::<ReplicaSortItem>::new(
            "ann_replicas",
            bundle_dir.join("replica_runs"),
            memory_budget_bytes,
            num_workers,
        )?;
        let internal_map: HashMap<_, &izzydb::node::PackedInternalNode> = tree_ref
            .internal_nodes
            .iter()
            .map(|(id, n)| (*id, n))
            .collect();
        let leaf_index: HashMap<_, usize> = tree_ref
            .leaves
            .iter()
            .enumerate()
            .map(|(i, l)| (l.leaf_id, i))
            .collect();
        let per_worker = tree_ref.leaves.len().div_ceil(num_workers).max(1);
        let ranges: Vec<(usize, usize)> = (0..tree_ref.leaves.len())
            .step_by(per_worker)
            .map(|s| (s, (s + per_worker).min(tree_ref.leaves.len())))
            .collect();
        pool.install(|| -> Result<()> {
            ranges
                .par_iter()
                .try_for_each(|&(start, end)| -> Result<()> {
                    let mut shard = sorter.shard();
                    for li in start..end {
                        for entry in &tree_ref.leaves[li].entries {
                            let vec = read_entry_vec(entry);
                            let targets = secondary_replica_targets(
                                tree_ref,
                                config,
                                dim,
                                &internal_map,
                                &leaf_index,
                                entry,
                                vec,
                            );
                            for t in targets {
                                shard.push(ReplicaSortItem {
                                    leaf_id: tree_ref.leaves[t].leaf_id,
                                    row_id: entry.row_id,
                                    vec_idx: entry.vec_idx,
                                })?;
                            }
                        }
                    }
                    shard.finish()
                })
        })?;

        let mut sorted = sorter.into_sorted_iter()?;
        let mut peeked = sorted.next_item()?;
        let mut order: Vec<usize> = (0..tree_ref.leaves.len()).collect();
        order.sort_unstable_by_key(|&i| tree_ref.leaves[i].leaf_id);
        let cap = izzydb::leaf_replica_cap(config.max_leaf_size);
        let mut sink = SstSink::new(
            bundle_dir.to_path_buf(),
            CF_LEAF_ENTRIES,
            &leaf_opts,
            target_sst_bytes,
            format!("{CF_LEAF_ENTRIES}/part-00"),
        );
        let mut total_entries: u64 = 0;
        let mut batch: Vec<LeafPackJob<'_>> = Vec::with_capacity(LEAF_PACK_BATCH);
        for &li in &order {
            let leaf = &tree_ref.leaves[li];
            while peeked.as_ref().is_some_and(|p| p.leaf_id < leaf.leaf_id) {
                peeked = sorted.next_item()?;
            }
            let mut entries: Vec<VecEntry> = leaf.entries.clone();
            let mut seen: HashSet<izzydb::config::RowId> =
                entries.iter().map(|e| e.row_id).collect();
            while peeked.as_ref().is_some_and(|p| p.leaf_id == leaf.leaf_id) {
                let item = peeked.take().unwrap();
                peeked = sorted.next_item()?;
                if entries.len() >= cap {
                    continue;
                }
                if seen.insert(item.row_id) {
                    entries.push(VecEntry {
                        row_id: item.row_id,
                        vec_idx: item.vec_idx,
                    });
                }
            }
            total_entries += entries.len() as u64;
            batch.push(LeafPackJob {
                leaf_id: leaf.leaf_id,
                parent_id: leaf.parent_id,
                centroid: &leaf.centroid,
                entries,
            });
            if batch.len() >= LEAF_PACK_BATCH {
                flush_leaf_pack_batch(
                    &mut batch,
                    &mut sink,
                    &mut summaries,
                    dim,
                    quantizer,
                    &specs,
                    docs_idx_mmap,
                    docs_shards,
                    &read_entry_vec,
                    config.rabitq_bits,
                    pool,
                )?;
            }
        }
        if !batch.is_empty() {
            flush_leaf_pack_batch(
                &mut batch,
                &mut sink,
                &mut summaries,
                dim,
                quantizer,
                &specs,
                docs_idx_mmap,
                docs_shards,
                &read_entry_vec,
                config.rabitq_bits,
                pool,
            )?;
        }
        tree.meta.num_leaf_entries = total_entries;
        leaf_ssts.extend(sink.finish()?);
    } else {
        tree.meta.num_leaf_entries = tree.leaves.iter().map(|l| l.entries.len() as u64).sum();
        let per_worker = tree.leaves.len().div_ceil(num_workers).max(1);
        let ranges: Vec<(usize, usize)> = (0..tree.leaves.len())
            .step_by(per_worker)
            .map(|s| (s, (s + per_worker).min(tree.leaves.len())))
            .collect();

        type WorkerLeafOutput = (Vec<SstFileInfo>, Vec<(u32, NodeSummary)>);
        let results: Vec<WorkerLeafOutput> = pool.install(|| -> Result<Vec<_>> {
            ranges
                .par_iter()
                .enumerate()
                .map(|(w_idx, &(start, end))| {
                    let mut sink = SstSink::new(
                        bundle_dir.to_path_buf(),
                        CF_LEAF_ENTRIES,
                        &leaf_opts,
                        target_sst_bytes,
                        format!("{CF_LEAF_ENTRIES}/part-{w_idx:02}"),
                    );
                    let mut scratch = izzydb::rabitq::EncodeScratch::default();
                    let mut worker_summaries = Vec::with_capacity(end - start);
                    for leaf in &tree.leaves[start..end] {
                        let (packed, summary) = pack_leaf(
                            leaf.leaf_id,
                            leaf.parent_id,
                            &leaf.centroid,
                            &leaf.entries,
                            dim,
                            quantizer,
                            &mut scratch,
                            &specs,
                            docs_idx_mmap,
                            docs_shards,
                            &read_entry_vec,
                            config.rabitq_bits,
                        )?;
                        if let Some(s) = summary {
                            worker_summaries.push(s);
                        }
                        sink.put(
                            &node_key(leaf.leaf_id),
                            &packed.encode(dim, padded_dim, rabitq_words),
                        )?;
                    }
                    Ok((sink.finish()?, worker_summaries))
                })
                .collect::<Result<Vec<_>>>()
        })?;

        let mut collected = Vec::new();
        for (leaf_files, leaf_summaries) in results {
            collected.extend(leaf_files);
            for (id, summary) in leaf_summaries {
                summaries.insert(id, summary);
            }
        }
        leaf_ssts.extend(collected);
    }

    let mut summary_ssts = Vec::new();
    if !summaries.is_empty() {
        let mut internals: Vec<&(izzydb::config::NodeId, izzydb::node::PackedInternalNode)> =
            tree.internal_nodes.iter().collect();
        internals.sort_unstable_by_key(|&&(nid, ref node)| (node.level, nid));
        for &(nid, node) in &internals {
            let mut summary = NodeSummary {
                row_count: 0,
                attrs: Vec::new(),
                complete: true,
            };
            for &child in &node.child_ids {
                match summaries.get(&child) {
                    Some(child_summary) => summary.merge_child(child_summary),
                    None => summary.complete = false,
                }
            }
            summaries.insert(*nid, summary);
        }

        let summary_opts = cf_options_for(CF_NODE_SUMMARIES, &block_cache)?;
        let mut summary_sink = SstSink::new(
            bundle_dir.to_path_buf(),
            CF_NODE_SUMMARIES,
            &summary_opts,
            target_sst_bytes,
            format!("{CF_NODE_SUMMARIES}/part-00"),
        );
        let mut ids: Vec<izzydb::config::NodeId> = summaries.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            summary_sink.put(&node_key(id), &summaries[&id].encode())?;
        }
        summary_ssts = summary_sink.finish()?;
    }

    Ok(LeafEmitOutput {
        leaf_ssts,
        summary_ssts,
    })
}
