//! ANN on-disk format performance tests: F16 vector storage, 2-bit inline RaBitQ
//! leaves, and pipelined leaf I/O + scan overlap.

use std::collections::{HashMap, HashSet};

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

use izzydb::config::{DistanceMetric, VectorStorageDtype};
use izzydb::metric::{l2_squared, prepare_vector};
use izzydb::node::CentroidGraph;
use izzydb::{
    AnnSearchProfile, AttributeType, Attributes, Collection, CollectionConfig, CompactionOptions,
    DocId, Filter, SearchOptions, TreeConfig, VacuumBudget,
};

fn base_tree(dim: usize) -> TreeConfig {
    TreeConfig {
        dim,
        metric: DistanceMetric::L2Squared,
        vector_storage_dtype: VectorStorageDtype::F32,
        rabitq_bits: 1,
        min_internal_fanout: 2,
        max_internal_fanout: 8,
        min_leaf_size: 2,
        max_leaf_size: 8,
        insert_beam_width: 4,
        lire_neighbor_count: 4,
        enable_lire: true,
        centroid_drift_eps: 1e-4,
        max_replicas: 1,
        boundary_epsilon: 0.0,
        soar_lambda: 0.0,
        enable_rng_pruning: false,
    }
}

fn brute_force(
    live: &HashMap<DocId, Vec<f32>>,
    query: &[f32],
    k: usize,
) -> Vec<DocId> {
    let mut scored: Vec<(DocId, f32)> = live
        .iter()
        .map(|(&id, v)| (id, l2_squared(query, v)))
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored.into_iter().map(|(id, _)| id).collect()
}

#[test]
fn f16_vector_storage_online_seal_compaction_search_and_get() {
    let dim = 8;
    let dir = TempDir::new().unwrap();
    let mut cfg = base_tree(dim);
    cfg.vector_storage_dtype = VectorStorageDtype::F16;
    let ccfg = CollectionConfig::new(cfg.clone())
        .with_seal_rows(32)
        .with_attribute("cat", AttributeType::String, true);
    let mut col = Collection::open(dir.path(), ccfg.clone()).unwrap();

    // Integer/quarter coordinates are exact in both F32 and F16 so distance ordering is
    // identical after F16 round-tripping.
    let make_vec = |i: u64| -> Vec<f32> {
        (0..dim)
            .map(|d| {
                let x = ((i * 13 + d as u64 * 7) % 29) as f32;
                if (i + d as u64).is_multiple_of(4) {
                    x + 0.25
                } else {
                    x
                }
            })
            .collect()
    };
    let mut live: HashMap<DocId, Vec<f32>> = HashMap::new();
    for id in 0..140u64 {
        let v = make_vec(id);
        let mut attrs = Attributes::new();
        attrs.insert("cat".into(), if id % 2 == 0 { "even".into() } else { "odd".into() });
        col.upsert(id, Some(&v), attrs).unwrap();
        live.insert(id, v);
    }
    // Mixed open (f32 `cf_vectors`) + sealed (f16 `cf_vector_chunks`) reads and searches.
    col.verify_invariants().unwrap();
    for id in [0u64, 31, 32, 127, 128, 139] {
        let doc = col.get(id).unwrap().unwrap();
        assert_eq!(doc.embedding.as_ref().unwrap(), &live[&id]);
    }
    let mixed_query = vec![50.25f32; dim];
    let mixed_opts = SearchOptions::new(5, 8).with_nprobe(128).with_rerank(200);
    let mixed_got: Vec<DocId> = col
        .search(&mixed_query, mixed_opts, None)
        .unwrap()
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert_eq!(mixed_got, brute_force(&live, &mixed_query, 5));
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_eq!(
        col.ann_meta().unwrap().vector_dtype,
        VectorStorageDtype::F16
    );

    // Point reads decode F16 chunks transparently.
    for id in [0u64, 17, 63, 64, 139] {
        let doc = col.get(id).unwrap().unwrap();
        assert_eq!(doc.embedding.as_ref().unwrap(), &live[&id]);
    }

    // Delete >30% of rows across sealed segments and compact so vectors are rewritten
    // from F16 chunks into the destination segment's F16 chunks.
    let deleted: Vec<DocId> = (0..140u64).filter(|id| id % 3 == 0).collect();
    col.delete_batch(&deleted).unwrap();
    for id in &deleted {
        live.remove(id);
    }
    col.seal().unwrap();
    let stats = col.compact(CompactionOptions::default()).unwrap();
    assert!(
        stats.segments_forwarded + stats.segments_retired > 0,
        "compaction should rewrite deleted-heavy sealed segments: {stats:?}"
    );
    col.verify_invariants().unwrap();

    // Unfiltered exact search matches brute force after F16 compaction.
    let query = make_vec(22);
    let opts = SearchOptions::new(5, 8).with_nprobe(128).with_rerank(200);
    let got: Vec<DocId> = col
        .search(&query, opts, None)
        .unwrap()
        .into_iter()
        .map(|h| h.id)
        .collect();
    let expected = brute_force(&live, &query, 5);
    assert_eq!(got, expected);

    // Filtered search over the F16-encoded sealed collection.
    let filtered = col
        .search(&query, opts, Some(&Filter::Eq("cat".into(), "even".into())))
        .unwrap();
    assert!(!filtered.is_empty());
    for hit in &filtered {
        let doc = col.get(hit.id).unwrap().unwrap();
        assert_eq!(doc.attributes.get("cat"), Some(&izzydb::AttributeValue::String("even".into())));
    }

    // Reopen with matching F16 config; mismatched dtype must fail as ConfigMismatch.
    drop(col);
    let mut wrong = ccfg.clone();
    if let Some(tree) = wrong.vector.as_mut() {
        tree.vector_storage_dtype = VectorStorageDtype::F32;
    }
    let err = match Collection::open(dir.path(), wrong) {
        Ok(_) => panic!("mismatched vector_storage_dtype must fail to open"),
        Err(e) => e,
    };
    assert!(matches!(err, izzydb::TreeError::ConfigMismatch { .. }), "{err:?}");

    let col = Collection::open(dir.path(), ccfg).unwrap();
    col.verify_invariants().unwrap();
    let got2: Vec<DocId> = col
        .search(&query, opts, None)
        .unwrap()
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert_eq!(got2, expected);
}

#[test]
fn two_bit_rabitq_online_splits_lire_vacuum_search_and_reopen() {
    let dim = 16;
    let dir = TempDir::new().unwrap();
    let mut cfg = base_tree(dim);
    cfg.rabitq_bits = 2;
    cfg.max_replicas = 2;
    cfg.boundary_epsilon = 0.4;
    cfg.soar_lambda = 0.5;
    cfg.min_leaf_size = 2;
    cfg.max_leaf_size = 8;
    let ccfg = CollectionConfig::new(cfg.clone())
        .with_seal_rows(64)
        .with_attribute("cluster", AttributeType::String, true);
    let mut col = Collection::open(dir.path(), ccfg.clone()).unwrap();

    let mut rng = SmallRng::seed_from_u64(2026);
    let n_clusters = 8usize;
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| rng.random_range(-1.0f32..1.0f32)).collect())
        .collect();
    let mut live: HashMap<DocId, Vec<f32>> = HashMap::new();
    for id in 0..160u64 {
        let c = &centers[(id as usize) % n_clusters];
        let v: Vec<f32> = c
            .iter()
            .map(|&x| x + rng.random_range(-0.15f32..0.15f32))
            .collect();
        let mut attrs = Attributes::new();
        attrs.insert(
            "cluster".into(),
            format!("c{}", id as usize % n_clusters).into(),
        );
        col.upsert(id, Some(&v), attrs).unwrap();
        live.insert(id, v);
    }
    // Online update of an existing row (in-place tree mutation path).
    let updated: Vec<f32> = (0..dim).map(|d| 0.5 + d as f32 * 0.01).collect();
    col.upsert(7, Some(&updated), Attributes::new()).unwrap();
    live.insert(7, updated);
    col.verify_invariants().unwrap();
    assert_eq!(col.ann_meta().unwrap().rabitq_bits, 2);

    // Delete a slice and vacuum stale slots / merges with 2-bit leaves.
    let deleted: Vec<DocId> = (0..160u64).filter(|id| id % 4 == 0).collect();
    col.delete_batch(&deleted).unwrap();
    for id in &deleted {
        live.remove(id);
    }
    let vac = col.vacuum_ann(VacuumBudget::unlimited()).unwrap();
    assert!(vac.stale_slots_dropped > 0 || vac.leaves_rewritten > 0, "{vac:?}");
    col.verify_invariants().unwrap();

    // Every non-empty decoded leaf must carry inline 2-bit ex_codes/ex_scales.
    let leaves = col.storage().all_leaf_nodes().unwrap();
    assert!(!leaves.is_empty());
    let mut nonempty_leaves = 0usize;
    for (_, leaf) in &leaves {
        if leaf.slot_cap == 0 {
            continue;
        }
        nonempty_leaves += 1;
        let padded = leaf.slot_cap.next_multiple_of(8);
        let words = dim.next_power_of_two().max(64) / 64;
        assert_eq!(leaf.ex_codes.len(), padded * words);
        assert_eq!(leaf.ex_scales.len(), padded);
    }
    assert!(nonempty_leaves > 0);

    // Reopen with matching 2-bit config; mismatched bits must fail.
    drop(col);
    let mut wrong = ccfg.clone();
    if let Some(tree) = wrong.vector.as_mut() {
        tree.rabitq_bits = 1;
    }
    assert!(matches!(
        Collection::open(dir.path(), wrong),
        Err(izzydb::TreeError::ConfigMismatch { .. })
    ));
    let col = Collection::open(dir.path(), ccfg).unwrap();
    col.verify_invariants().unwrap();

    // Queries over all leaves with a full rerank match brute force.
    let opts = SearchOptions::new(10, 8).with_nprobe(256).with_rerank(200);
    let mut queries = Vec::new();
    for c in &centers {
        for _ in 0..3 {
            queries.push(
                c.iter()
                    .map(|&x| x + rng.random_range(-0.15f32..0.15f32))
                    .collect::<Vec<f32>>(),
            );
        }
    }
    for q in &queries {
        let qp = prepare_vector(q, dim, DistanceMetric::L2Squared).unwrap();
        let got: Vec<DocId> = col
            .search(q, opts, None)
            .unwrap()
            .into_iter()
            .map(|h| h.id)
            .collect();
        let expected = brute_force(&live, &qp, 10);
        assert_eq!(got, expected, "2-bit search mismatch for query");
    }

    // Filtered search exercises masked traversal over 2-bit leaves.
    let q = &queries[0];
    let filtered = col
        .search(
            q,
            opts,
            Some(&Filter::Eq("cluster".into(), "c1".into())),
        )
        .unwrap();
    assert!(!filtered.is_empty());
    for hit in &filtered {
        assert_eq!(hit.id % n_clusters as u64, 1);
    }
    let doc = col.get(7).unwrap().unwrap();
    assert_eq!(doc.embedding.as_ref().unwrap(), &live[&7]);
}

#[test]
fn pipelined_leaf_scan_matches_exact_and_stale_graph_falls_back() {
    let dim = 16;
    let dir = TempDir::new().unwrap();
    let mut cfg = base_tree(dim);
    cfg.min_leaf_size = 2;
    cfg.max_leaf_size = 8;
    cfg.enable_lire = false;
    let ccfg = CollectionConfig::new(cfg).with_seal_rows(256);
    let mut col = Collection::open(dir.path(), ccfg).unwrap();

    let mut rng = SmallRng::seed_from_u64(777);
    let n_clusters = 24usize;
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| rng.random_range(-1.0f32..1.0f32)).collect())
        .collect();
    let mut docs: Vec<(DocId, Vec<f32>)> = Vec::new();
    let mut live: HashMap<DocId, Vec<f32>> = HashMap::new();
    for id in 0..720u64 {
        let c = &centers[(id as usize) % n_clusters];
        let v: Vec<f32> = c
            .iter()
            .map(|&x| x + rng.random_range(-0.2f32..0.2f32))
            .collect();
        docs.push((id, v.clone()));
        live.insert(id, v);
    }
    col.upsert_batch(
        &docs
            .iter()
            .map(|(id, v)| izzydb::Document {
                id: *id,
                embedding: Some(v.clone()),
                attributes: Attributes::new(),
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    let leaf_count = col.storage().all_leaf_nodes().unwrap().len();
    assert!(
        leaf_count >= 32,
        "need >=32 leaves to exercise pipelined leaf I/O, got {leaf_count}"
    );

    let query = &docs[123].1;
    let opts = SearchOptions::new(10, 16)
        .with_nprobe(leaf_count + 8)
        .with_rerank(live.len() + 16);
    let mut profile = AnnSearchProfile::default();
    let hits = col
        .search_with_ann_profile(query, opts, None, &mut profile)
        .unwrap();
    assert_eq!(profile.leaves_probed, leaf_count);
    assert!(profile.leaves_probed >= 32);
    assert!(profile.leaf_io_ns > 0, "profile should record leaf I/O time");
    assert!(profile.leaf_scan_ns > 0, "profile should record leaf scan time");
    let got: Vec<DocId> = hits.iter().map(|h| h.id).collect();
    let qp = prepare_vector(query, dim, DistanceMetric::L2Squared).unwrap();
    assert_eq!(got, brute_force(&live, &qp, 10));

    // Pipelined exact results also hold for a second query when no profile is attached.
    let query2 = &docs[650].1;
    let got2: Vec<DocId> = col
        .search(query2, opts, None)
        .unwrap()
        .into_iter()
        .map(|h| h.id)
        .collect();
    let qp2 = prepare_vector(query2, dim, DistanceMetric::L2Squared).unwrap();
    assert_eq!(got2, brute_force(&live, &qp2, 10));

    // Persist a stale centroid graph with >=32 fake leaf ids so the stale-graph fallback
    // runs through the pipelined (multi-wave) `score_leaf_ids` path and must survive the
    // first wave's missing-leaf signal.
    let fake_ids: Vec<u32> = (900_001..=900_096).collect();
    let fake_flat = vec![0.0f32; fake_ids.len() * dim];
    let fake = CentroidGraph::build(
        &fake_ids,
        &fake_flat,
        dim,
        DistanceMetric::L2Squared,
        4,
        128,
    );
    col.storage().put_centroid_graph(&fake).unwrap();
    drop(col);
    let ccfg = CollectionConfig::new(base_tree(dim))
        .with_seal_rows(256);
    // Reopen with the same config shape.
    let mut reopen_cfg = ccfg;
    if let Some(tree) = reopen_cfg.vector.as_mut() {
        tree.min_leaf_size = 2;
        tree.max_leaf_size = 8;
        tree.enable_lire = false;
    }
    let col = Collection::open(dir.path(), reopen_cfg).unwrap();
    let graph_opts = SearchOptions::new(10, 16)
        .with_nprobe(leaf_count + 8)
        .with_rerank(live.len() + 16)
        .with_centroid_graph(true);
    let mut profile = AnnSearchProfile::default();
    let hits = col
        .search_with_ann_profile(query, graph_opts, None, &mut profile)
        .unwrap();
    assert!(profile.used_centroid_graph);
    assert!(profile.graph_fell_back, "stale fake graph must fall back to tree routing");
    assert!(!hits.is_empty());
    assert!(
        hits.iter().any(|h| h.id == 123),
        "tree fallback should retrieve the exact query source: {:?}",
        hits.iter().map(|h| h.id).collect::<HashSet<_>>()
    );
    col.verify_invariants().unwrap();

    // Even with the stale persisted graph, a filtered search remains consistent.
    let filtered = col
        .search(query, graph_opts, None)
        .unwrap();
    assert!(!filtered.is_empty());
}
