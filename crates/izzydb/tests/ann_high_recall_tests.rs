//! High-recall ANN tests: decoupled routing beam, auto-nprobe, centroid pruning, adaptive
//! probing, boundary/SOAR replication, centroid graph, and mutation/invariant parity.

use std::collections::{HashMap, HashSet};

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

use izzydb::metric::{prepare_vector, search_distance};
use izzydb::{
    AttributeType, Attributes, ClusteringTree, Collection, CollectionConfig, CompactionOptions,
    DistanceMetric, DocId, DocumentPatch, Filter, RowId, SearchOptions, TreeConfig,
    VacuumBudget,
};

fn clustered_config(dim: usize, max_replicas: u8) -> TreeConfig {
    TreeConfig {
        dim,
        metric: DistanceMetric::L2Squared,
        vector_storage_dtype: Default::default(),
        rabitq_bits: 1,
        min_internal_fanout: 4,
        max_internal_fanout: 16,
        min_leaf_size: 16,
        max_leaf_size: 48,
        insert_beam_width: 8,
        lire_neighbor_count: 8,
        enable_lire: true,
        centroid_drift_eps: 1e-4,
        max_replicas,
        boundary_epsilon: if max_replicas > 1 { 0.35 } else { 0.0 },
        soar_lambda: if max_replicas > 1 { 1.0 } else { 0.0 },
        enable_rng_pruning: max_replicas > 2,
    }
}

fn clustered_data(rng: &mut SmallRng, dim: usize, n_clusters: usize, per_cluster: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| rng.random_range(-3.0f32..3.0f32)).collect())
        .collect();
    let mut docs = Vec::new();
    for c in &centers {
        for _ in 0..per_cluster {
            docs.push(c.iter().map(|&x| x + rng.random_range(-0.15f32..0.15f32)).collect::<Vec<f32>>());
        }
    }
    (centers, docs)
}

fn brute_force_metric(
    doc_vecs: &HashMap<DocId, Vec<f32>>,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> Vec<DocId> {
    let q = prepare_vector(query, query.len(), metric).unwrap();
    let mut scored: Vec<(DocId, f32)> = doc_vecs
        .iter()
        .map(|(&id, v)| {
            let vp = prepare_vector(v, v.len(), metric).unwrap();
            (id, search_distance(metric, &q, &vp))
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored.into_iter().map(|(id, _)| id).collect()
}

fn brute_force(doc_vecs: &HashMap<DocId, Vec<f32>>, query: &[f32], k: usize) -> Vec<DocId> {
    brute_force_metric(doc_vecs, query, k, DistanceMetric::L2Squared)
}

fn recall_at_10(got: &[DocId], expected: &[DocId]) -> f32 {
    let exp: HashSet<DocId> = expected.iter().copied().collect();
    got.iter().filter(|id| exp.contains(id)).count() as f32 / expected.len().max(1) as f32
}

fn assert_no_dups(ids: &[DocId]) {
    let uniq: HashSet<DocId> = ids.iter().copied().collect();
    assert_eq!(uniq.len(), ids.len(), "duplicate DocIds in search results: {ids:?}");
}

fn build_collection(dir: &TempDir, cfg: TreeConfig, docs: &[(DocId, Vec<f32>)], with_cat: bool) -> Collection {
    let mut ccfg = CollectionConfig::new(cfg);
    if with_cat {
        ccfg = ccfg.with_attribute("cat", AttributeType::String, true);
    }
    let mut col = Collection::open(dir.path(), ccfg).unwrap();
    for (id, emb) in docs {
        let mut attrs = Attributes::new();
        if with_cat {
            attrs.insert("cat".into(), if id % 2 == 0 { "even".into() } else { "odd".into() });
        }
        col.upsert(*id, Some(emb), attrs).unwrap();
    }
    col
}

#[test]
fn high_recall_auto_prune_adaptive_and_graph() {
    let dim = 16;
    let mut rng = SmallRng::seed_from_u64(99);
    let (centers, doc_vecs) = clustered_data(&mut rng, dim, 12, 50);
    let docs: Vec<(DocId, Vec<f32>)> = doc_vecs.iter().enumerate().map(|(i, v)| (i as DocId + 1, v.clone())).collect();
    let oracle: HashMap<DocId, Vec<f32>> = docs.iter().cloned().collect();
    let mut queries: Vec<Vec<f32>> = Vec::new();
    for c in &centers {
        for _ in 0..3 {
            queries.push(c.iter().map(|&x| x + rng.random_range(-0.2f32..0.2f32)).collect());
        }
    }

    let dir = TempDir::new().unwrap();
    let mut col = build_collection(&dir, clustered_config(dim, 2), &docs, true);
    col.verify_invariants().unwrap();
    let meta = col.ann_meta().unwrap().clone();
    assert_eq!(meta.num_vectors, docs.len() as u64);
    assert_eq!(meta.max_replicas, 2);
    assert!(
        meta.num_leaf_entries > meta.num_vectors,
        "expected boundary replicas to add leaf entries: {} <= {}",
        meta.num_leaf_entries,
        meta.num_vectors
    );

    let variants: Vec<(&str, SearchOptions)> = vec![
        (
            "legacy-beam",
            SearchOptions::new(10, 64).with_rerank(200),
        ),
        ("auto", SearchOptions::auto(10).with_rerank(200)),
        (
            "centroid-prune",
            SearchOptions::new(10, 8).with_nprobe(128).with_rerank(200).with_centroid_prune_eps(0.6),
        ),
        (
            "adaptive",
            SearchOptions::new(10, 8).with_nprobe(128).with_rerank(200).with_adaptive_probing(true),
        ),
    ];
    for (name, opts) in &variants {
        let mut total = 0.0f32;
        for q in &queries {
            let hits = col.search(q, *opts, None).unwrap();
            let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
            assert_no_dups(&got);
            let expected = brute_force(&oracle, q, 10);
            total += recall_at_10(&got, &expected);
        }
        let avg = total / queries.len() as f32;
        assert!(avg >= 0.75, "{name}: avg recall@10 {avg:.3} below 0.75");
    }

    // Centroid graph routing.
    let n = col.build_centroid_graph().unwrap();
    assert!(n > 0, "centroid graph built over {n} leaves");
    let opts = SearchOptions::auto(10).with_rerank(200).with_centroid_graph(true);
    let mut total = 0.0f32;
    for q in &queries {
        let hits = col.search(q, opts, None).unwrap();
        let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
        assert_no_dups(&got);
        total += recall_at_10(&got, &brute_force(&oracle, q, 10));
    }
    let avg = total / queries.len() as f32;
    assert!(avg >= 0.75, "centroid-graph: avg recall@10 {avg:.3} below 0.75");

    // Filtered search stays duplicate-free and only returns matching rows.
    let opts = SearchOptions::new(10, 64).with_rerank(200);
    for q in &queries {
        let hits = col.search(q, opts, Some(&Filter::Eq("cat".into(), "even".into()))).unwrap();
        let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
        assert_no_dups(&got);
        for id in &got {
            assert_eq!(id % 2, 0, "filtered hit {id} is not an even-id doc");
        }
    }
}

#[test]
fn replicas_survive_mutations_and_vacuum() {
    let dim = 16;
    let mut rng = SmallRng::seed_from_u64(7);
    let (_centers, doc_vecs) = clustered_data(&mut rng, dim, 8, 40);
    let docs: Vec<(DocId, Vec<f32>)> =
        doc_vecs.iter().enumerate().map(|(i, v)| (i as DocId + 1, v.clone())).collect();

    let dir = TempDir::new().unwrap();
    let mut col = build_collection(&dir, clustered_config(dim, 3), &docs, false);
    col.verify_invariants().unwrap();

    // Delete a doc: it must vanish from results; invariants hold with replica upper bound.
    assert!(col.delete(1).unwrap());
    let q = docs[2].1.clone();
    let hits = col.search(&q, SearchOptions::new(10, 64).with_rerank(100), None).unwrap();
    assert!(!hits.iter().any(|h| h.id == 1));
    col.verify_invariants().unwrap();

    // Patch embedding of another doc.
    let new_vec: Vec<f32> = (0..dim).map(|_| rng.random_range(-3.0f32..3.0f32)).collect();
    col.patch(2, DocumentPatch::default().with_embedding(new_vec.clone())).unwrap();
    col.verify_invariants().unwrap();
    let hits = col.search(&new_vec, SearchOptions::new(5, 64).with_rerank(100), None).unwrap();
    assert_eq!(hits.first().map(|h| h.id), Some(2));

    // CoW upsert with a changed vector for the same id.
    let newer: Vec<f32> = (0..dim).map(|_| rng.random_range(-3.0f32..3.0f32)).collect();
    col.upsert(2, Some(&newer), Attributes::new()).unwrap();
    col.verify_invariants().unwrap();

    // Vacuum + compact keep invariants and search working without duplicates.
    col.vacuum_ann(VacuumBudget::unlimited()).unwrap();
    col.verify_invariants().unwrap();
    col.compact(CompactionOptions::default()).unwrap();
    col.verify_invariants().unwrap();
    let hits = col.search(&newer, SearchOptions::new(10, 64).with_rerank(100), None).unwrap();
    let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
    assert_no_dups(&got);
    assert_eq!(hits.first().map(|h| h.id), Some(2));
}

#[test]
fn clustering_tree_replicas_recall_and_invariants() {
    let dim = 16;
    let mut rng = SmallRng::seed_from_u64(1234);
    let (centers, doc_vecs) = clustered_data(&mut rng, dim, 10, 40);
    let dir = TempDir::new().unwrap();
    let mut tree = ClusteringTree::open(dir.path(), clustered_config(dim, 2)).unwrap();
    let mut rows: HashMap<RowId, Vec<f32>> = HashMap::new();
    for (i, v) in doc_vecs.iter().enumerate() {
        let row = RowId::new(0, i as u32);
        tree.insert_row(row, v).unwrap();
        rows.insert(row, v.clone());
    }
    let stats = tree.verify_invariants().unwrap();
    assert_eq!(stats.num_vectors, rows.len() as u64);
    assert!(tree.meta().num_leaf_entries > tree.meta().num_vectors);

    let mut total = 0.0f32;
    let nq = 20;
    for qi in 0..nq {
        let c = &centers[qi % centers.len()];
        let q: Vec<f32> = c.iter().map(|&x| x + rng.random_range(-0.2f32..0.2f32)).collect();
        let got = tree.search_with_rerank(&q, 10, 64, 200).unwrap();
        let got_ids: Vec<RowId> = got.iter().map(|&(id, _)| id).collect();
        let uniq: HashSet<RowId> = got_ids.iter().copied().collect();
        assert_eq!(uniq.len(), got_ids.len(), "duplicate RowIds in tree search");
        // Oracle over RowIds via DocId adapter (local = doc id here).
        let oracle_map: HashMap<DocId, Vec<f32>> =
            rows.iter().map(|(r, v)| (r.local() as DocId + 1, v.clone())).collect();
        let expected = brute_force(&oracle_map, &q, 10);
        let got_doc: Vec<DocId> = got_ids.iter().map(|r| r.local() as DocId + 1).collect();
        total += recall_at_10(&got_doc, &expected);
    }
    let avg = total / nq as f32;
    assert!(avg >= 0.75, "clustering-tree replica recall@10 {avg:.3} below 0.75");
}

#[test]
fn centroid_graph_stale_after_mutations_falls_back_and_persists() {
    use izzydb::node::CentroidGraph;
    let dim = 16;
    let mut rng = SmallRng::seed_from_u64(2026);
    let (centers, doc_vecs) = clustered_data(&mut rng, dim, 10, 40);
    let docs: Vec<(DocId, Vec<f32>)> =
        doc_vecs.iter().enumerate().map(|(i, v)| (i as DocId + 1, v.clone())).collect();
    let dir = TempDir::new().unwrap();
    let mut col = build_collection(&dir, clustered_config(dim, 1), &docs, false);
    let graph_opts = SearchOptions::new(10, 64).with_rerank(200).with_centroid_graph(true);

    // Build + persist; routed search works.
    let n = col.build_centroid_graph().unwrap();
    assert!(n > 0);
    let q0 = centers[0].clone();
    let hits = col.search(&q0, graph_opts, None).unwrap();
    assert!(!hits.is_empty());

    // Mutations (deletes, inserts causing splits, vacuum merges) structurally
    // change the tree: the graph must not yield CorruptedData afterwards.
    for id in 1..=120 {
        col.delete(id).unwrap();
    }
    let new_center: Vec<f32> = (0..dim).map(|_| 40.0).collect();
    for i in 0..50u64 {
        let v: Vec<f32> = new_center
            .iter()
            .map(|&x| x + rng.random_range(-0.2f32..0.2f32))
            .collect();
        col.upsert(10_000 + i, Some(&v), Attributes::new()).unwrap();
    }
    col.vacuum_ann(VacuumBudget::unlimited()).unwrap();
    col.verify_invariants().unwrap();
    let hits = col.search(&new_center, graph_opts, None).unwrap();
    assert!(
        hits.iter().any(|h| h.id >= 10_000),
        "graph search after mutations must find the new cluster: {hits:?}"
    );
    let hits = col.search(&q0, graph_opts, None).unwrap();
    assert!(hits.iter().all(|h| h.id > 120), "deleted docs leaked: {hits:?}");

    // A stale persisted sidecar naming nonexistent leaves (crash-window residue)
    // must fall back to tree traversal instead of CorruptedData on reopen.
    let fake = CentroidGraph::build(
        &[900_001, 900_002, 900_003, 900_004, 900_005, 900_006, 900_007, 900_008],
        &vec![0.0f32; 8 * dim],
        dim,
        DistanceMetric::L2Squared,
        4,
        16,
    );
    col.storage().put_centroid_graph(&fake).unwrap();
    drop(col);
    let col = Collection::open(dir.path(), CollectionConfig::new(clustered_config(dim, 1))).unwrap();
    // Overwrite the in-memory side effect: reopening loaded the fake graph; a query
    // at an exact stored vector must still return that doc first via tree fallback.
    let target = docs[200].clone();
    let hits = col.search(&target.1, graph_opts, None).unwrap();
    assert_eq!(hits.first().map(|h| h.id), Some(target.0), "stale-graph fallback failed: {hits:?}");
    col.verify_invariants().unwrap();
}

#[test]
fn v4_fastscan_dim96_l2_and_cosine_recall() {
    for (metric_idx, metric) in [DistanceMetric::L2Squared, DistanceMetric::Cosine]
        .into_iter()
        .enumerate()
    {
        let dim = 96;
        let mut rng = SmallRng::seed_from_u64(9600 + metric_idx as u64);
        let (centers, doc_vecs) = clustered_data(&mut rng, dim, 16, 30);
        let docs: Vec<(DocId, Vec<f32>)> = doc_vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i as DocId + 1, v.clone()))
            .collect();
        let oracle: HashMap<DocId, Vec<f32>> = docs.iter().cloned().collect();
        let dir = TempDir::new().unwrap();
        let mut cfg = clustered_config(dim, 1);
        cfg.metric = metric;
        let col = build_collection(&dir, cfg, &docs, false);
        col.verify_invariants().unwrap();

        let opts = SearchOptions::new(10, 64)
            .with_nprobe(128)
            .with_rerank(200);
        let mut total = 0.0f32;
        let mut nq = 0usize;
        for c in &centers {
            for _ in 0..3 {
                let q: Vec<f32> = c
                    .iter()
                    .map(|&x| x + rng.random_range(-0.2f32..0.2f32))
                    .collect();
                let hits = col.search(&q, opts, None).unwrap();
                let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
                assert_no_dups(&got);
                let expected = brute_force_metric(&oracle, &q, 10, metric);
                total += recall_at_10(&got, &expected);
                nq += 1;
            }
        }
        let avg = total / nq as f32;
        assert!(
            avg >= 0.95,
            "{metric:?} dim=96 v5 Fastscan avg recall@10 {avg:.3} below 0.95"
        );
    }
}
