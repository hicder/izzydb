use izzydb_core::config::{DistanceMetric, RowId};
use izzydb_rabitq::RabitqQuantizer;

use super::*;

#[test]
fn test_packed_leaf_node_insert_remove_roundtrip() {
    let dim = 5;
    let padded_dim = 64;
    let words = 1;
    let mut leaf = PackedLeafNode::empty(Some(9), dim, padded_dim);

    let r30 = RowId::new(1, 30);
    let r10 = RowId::new(0, 10);
    let r20 = RowId::new(2, 20);
    let r40 = RowId::new(3, 40);

    assert_eq!(leaf.upsert_entry(r30, None, 1.5, 2.0, &[0xAA], 4, words), 0);
    assert_eq!(leaf.upsert_entry(r10, None, 0.5, 1.0, &[0x11], 2, words), 1);
    assert_eq!(leaf.upsert_entry(r20, None, 2.5, 3.0, &[0x55], 4, words), 2);
    assert_eq!(leaf.slot_cap, 3);
    assert_eq!(leaf.live_count, 3);

    let bytes = leaf.encode(dim, padded_dim, words);
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(leaf, decoded);

    // Removing slot 1 (r10) keeps slot 0 (r30) and slot 2 (r20) untouched!
    assert_eq!(leaf.remove_entry(r10, Some(1), words), Some(1));
    assert_eq!(leaf.live_count, 2);
    assert_eq!(leaf.slot_cap, 3);
    assert!(!leaf.is_live(1));
    assert!(leaf.is_live(0));
    assert!(leaf.is_live(2));
    assert_eq!(leaf.row_id(0), r30);
    assert_eq!(leaf.row_id(2), r20);

    // Next insert reuses free slot 1!
    assert_eq!(leaf.upsert_entry(r40, None, 3.5, 4.0, &[0xFF], 8, words), 1);
    assert_eq!(leaf.live_count, 3);
    assert_eq!(leaf.slot_cap, 3);
    assert_eq!(leaf.row_id(1), r40);

    // Multi-word test
    let words2 = 3;
    let mut leaf2 = PackedLeafNode::empty(None, dim, 192);
    let s2 = leaf2.upsert_entry(RowId::new(0, 2), None, 1.0, 1.0, &[1, 2, 3], 6, words2);
    let s4 = leaf2.upsert_entry(RowId::new(0, 4), None, 2.0, 2.0, &[4, 5, 6], 6, words2);
    let s1 = leaf2.upsert_entry(RowId::new(0, 1), None, 3.0, 3.0, &[7, 8, 9], 7, words2);
    let s3 = leaf2.upsert_entry(RowId::new(0, 3), None, 4.0, 4.0, &[10, 11, 12], 7, words2);
    assert_eq!((s2, s4, s1, s3), (0, 1, 2, 3));
    assert_eq!(leaf2.entry_code_word(2, 1, words2), 8);
    assert_eq!(leaf2.entry_code_word(3, 2, words2), 12);
    let bytes2 = leaf2.encode(dim, 192, words2);
    assert_eq!(
        PackedLeafNode::decode(&bytes2, dim, 192, words2).unwrap(),
        leaf2
    );

    // AnnMeta roundtrip
    let meta = AnnMeta {
        root_id: 1,
        root_level: 2,
        next_node_id: 99,
        dim: 128,
        metric: DistanceMetric::Cosine,
        num_vectors: 1000,
        rabitq_seed: 42,
        rabitq_bits: 1,
        stale_rows: 17,
        vacuum_epoch: 3,
        vacuum_cursor: 55,
        num_leaf_entries: 1700,
        max_replicas: 3,
    };
    assert_eq!(AnnMeta::decode(&meta.encode()).unwrap(), meta);
}

#[test]
fn test_packed_leaf_node_v4_fastscan_roundtrip_and_view() {
    use izzydb_rabitq::error_factor_from_factors;
    let dim = 96;
    let quantizer = RabitqQuantizer::new(dim, 7);
    let padded_dim = quantizer.padded_dim();
    let words = quantizer.num_words();
    let centroid: Vec<f32> = (0..dim).map(|i| i as f32 * 0.01).collect();
    let n = 37usize; // not a multiple of 8 or 32: exercises both padding tails
    let row_ids: Vec<RowId> = (0..n as u32).map(|i| RowId::new(1, i * 3)).collect();
    let mut flat: Vec<f32> = Vec::with_capacity(n * dim);
    let mut scratch = izzydb_rabitq::EncodeScratch::default();
    for r in 0..n {
        for (d, &c) in centroid.iter().enumerate() {
            flat.push(c + ((r * 31 + d * 7) % 11) as f32 * 0.05 - 0.25);
        }
    }
    let leaf = PackedLeafNode::from_entries(
        Some(4),
        centroid.clone(),
        &row_ids,
        &flat,
        &quantizer,
        dim,
        &mut scratch,
    );
    let bytes = leaf.encode(dim, padded_dim, words);
    assert_eq!(bytes[20], LEAF_FORMAT_VERSION);
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(leaf, decoded);
    // In-place update after decode round-trips through the transposed layout.
    let mut decoded = decoded;
    let new_code = vec![0xDEAD_BEEFu64; words];
    decoded.upsert_entry(RowId::new(2, 99), None, 1.25, 2.5, &new_code, 62, words);
    let bytes2 = decoded.encode(dim, padded_dim, words);
    let decoded2 = PackedLeafNode::decode(&bytes2, dim, padded_dim, words).unwrap();
    assert_eq!(decoded, decoded2);
    let slot = decoded2.find_slot(RowId::new(2, 99)).unwrap();
    for (w, &want) in new_code.iter().enumerate() {
        assert_eq!(decoded2.entry_code_word(slot, w, words), want);
    }

    // View exposes v4 transposed codes + stored f_errors matching the derived factors.
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(view.format_version, LEAF_FORMAT_VERSION);
    assert_eq!(
        view.codes_bytes.len(),
        n.div_ceil(32) * (padded_dim / 4) * 16
    );
    assert_eq!(view.f_errors_bytes.len(), view.padded_slots * 4);
    for slot in 0..n {
        let stored = f32::from_le_bytes(
            view.f_errors_bytes[slot * 4..slot * 4 + 4].try_into().unwrap(),
        );
        let derived = error_factor_from_factors(
            leaf.res_norm_sqs[slot],
            leaf.scales[slot],
            padded_dim,
        );
        assert_eq!(stored.to_bits(), derived.to_bits(), "slot {slot}");
    }
}

#[test]
fn test_packed_leaf_node_v3_compat_decode() {
    // Hand-build a v3 blob (8-wide tiled codes, no f_errors) and decode it.
    let dim = 5;
    let padded_dim = 64;
    let words = 1usize;
    let mut leaf = PackedLeafNode::empty(Some(9), dim, padded_dim);
    leaf.upsert_entry(RowId::new(1, 30), None, 1.5, 2.0, &[0xAA], 4, words);
    leaf.upsert_entry(RowId::new(0, 10), None, 0.5, 1.0, &[0x11], 2, words);
    let padded_slots = leaf.slot_cap.next_multiple_of(8);
    let mask_words = leaf.slot_cap.div_ceil(64);
    let mut buf = Vec::new();
    buf.push(1u8); // has parent
    buf.push(0u8); // popcount u16
    buf.extend_from_slice(&(mask_words as u16).to_le_bytes());
    buf.extend_from_slice(&(leaf.slot_cap as u32).to_le_bytes());
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&(leaf.live_count as u32).to_le_bytes());
    buf.extend_from_slice(&leaf.stale_hint.to_le_bytes());
    buf.push(LEAF_FORMAT_VERSION_V3);
    buf.extend_from_slice(&[0, 0, 0]); // attr_len
    for &v in &leaf.live_mask {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.row_ids {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.codes {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.res_norm_sqs {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.scales {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.centroid {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &leaf.rotated_centroid {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &p in &leaf.code_popcounts {
        buf.extend_from_slice(&(p as u16).to_le_bytes());
    }
    assert_eq!(buf.len(), 24 + mask_words * 8 + padded_slots * (8 + 8 + 8) + (dim + padded_dim) * 4 + padded_slots * 2);
    let view = LeafNodeView::parse(&buf, dim, padded_dim, words).unwrap();
    assert_eq!(view.format_version, LEAF_FORMAT_VERSION_V3);
    assert!(view.f_errors_bytes.is_empty());
    let decoded = PackedLeafNode::decode(&buf, dim, padded_dim, words).unwrap();
    assert_eq!(leaf, decoded);
    // Re-encoding a v3-decoded leaf emits v4 and decodes back identically.
    let v4 = decoded.encode(dim, padded_dim, words);
    assert_eq!(v4[20], LEAF_FORMAT_VERSION);
    assert_eq!(
        PackedLeafNode::decode(&v4, dim, padded_dim, words).unwrap(),
        leaf
    );
}

#[test]
fn test_packed_internal_node_v3_rabitq_roundtrip() {
    let dim = 8;
    let quantizer = RabitqQuantizer::new(dim, 42);
    let words = quantizer.num_words();
    let c0: Vec<f32> = (0..dim).map(|i| i as f32 * 0.1 + 1.0).collect();
    let c1: Vec<f32> = (0..dim).map(|i| -(i as f32) * 0.2).collect();
    let c2: Vec<f32> = (0..dim).map(|i| (i as f32).sin()).collect();
    let mut node = PackedInternalNode::from_children(
        1,
        None,
        &[(10, 5, &c0), (20, 7, &c1), (30, 9, &c2)],
        dim,
        DistanceMetric::L2Squared,
    );
    assert!(!node.has_rabitq_codes());
    let empty_bytes = node.encode(dim, words);
    assert_eq!(
        PackedInternalNode::decode(&empty_bytes, dim, words).unwrap(),
        node
    );

    let routing_ref = vec![0.25f32; dim];
    node.rebuild_child_codes(&quantizer, &routing_ref, dim);
    assert!(node.has_rabitq_codes());
    assert_eq!(node.child_codes.len(), 8 * words);
    let bytes = node.encode(dim, words);
    let decoded = PackedInternalNode::decode(&bytes, dim, words).unwrap();
    assert_eq!(decoded, node);
}

#[test]
fn test_ann_meta_v1_decode_defaults() {
    let dim = 8;
    let words = 1;
    let leaf = PackedLeafNode::empty(None, dim, 64);
    let _ = words;
    let _ = leaf;
    // Hand-build a v1 (51-byte) AnnMeta and decode: replica fields take v1 defaults.
    let mut v1 = [0u8; 51];
    v1[0..4].copy_from_slice(&1u32.to_le_bytes());
    v1[4] = 2;
    v1[5..9].copy_from_slice(&99u32.to_le_bytes());
    v1[9..13].copy_from_slice(&128u32.to_le_bytes());
    v1[13] = DistanceMetric::Cosine.as_u8();
    v1[14..22].copy_from_slice(&1000u64.to_le_bytes());
    v1[22..30].copy_from_slice(&42u64.to_le_bytes());
    v1[30] = 1;
    v1[31..39].copy_from_slice(&17u64.to_le_bytes());
    v1[39..47].copy_from_slice(&3u64.to_le_bytes());
    v1[47..51].copy_from_slice(&55u32.to_le_bytes());
    let meta = AnnMeta::decode(&v1).unwrap();
    assert_eq!(meta.num_vectors, 1000);
    assert_eq!(meta.num_leaf_entries, 1000);
    assert_eq!(meta.max_replicas, 1);
    // Re-encoding emits v2 (60 bytes) and round-trips.
    let enc = meta.encode();
    assert_eq!(enc.len(), 60);
    assert_eq!(AnnMeta::decode(&enc).unwrap(), meta);
}

#[test]
fn test_flat_centroid_tree_parity_and_upsert() {
    use std::collections::HashMap;
    let dim = 4;
    let quantizer = RabitqQuantizer::new(dim, 42);
    let words = quantizer.num_words();
    let c = |seed: f32| -> Vec<f32> { (0..dim).map(|i| seed + i as f32 * 0.1).collect() };
    let mut node7 = PackedInternalNode::from_children(
        1,
        Some(3),
        &[(10, 5, &c(1.0)), (20, 7, &c(2.0))],
        dim,
        DistanceMetric::L2Squared,
    );
    let routing_ref = vec![0.25f32; dim];
    node7.rebuild_child_codes(&quantizer, &routing_ref, dim);
    let node3 = PackedInternalNode::from_children(
        2,
        None,
        &[(7, 12, &c(1.5))],
        dim,
        DistanceMetric::L2Squared,
    );
    let mut map: HashMap<u32, PackedInternalNode> = HashMap::new();
    map.insert(7, node7.clone());
    map.insert(3, node3);
    let mut flat = FlatCentroidTree::build(&map, dim, words);
    assert_eq!(flat.node_count(), 2);
    let view = flat.get(7).expect("node 7 in flat arena");
    assert_eq!(view.child_ids(), &[10, 20]);
    assert_eq!(view.child_centroid(1, dim), &c(2.0)[..]);
    assert!(view.has_rabitq_codes());
    assert_eq!(view.child_codes_bytes().len(), 8 * words * 8);
    assert!(flat.f16_usable);
    let f16_expected: Vec<u16> = c(1.0)
        .iter()
        .chain(c(2.0).iter())
        .map(|&x| f32_to_f16_bits(x))
        .collect();
    assert_eq!(view.child_centroids_f16(), &f16_expected[..]);
    assert_eq!(view.child_dense_indices(), &[u32::MAX, u32::MAX]);
    assert_eq!(flat.get_dense(0).child_ids(), &[7]);
    assert_eq!(flat.get_dense(0).child_dense_indices(), &[1]);
    assert_eq!(flat.root_dense_idx(7), Some(1));
    // Incremental same-fanout update path.
    node7.child_centroids[0..dim].copy_from_slice(&c(9.0));
    assert!(flat.upsert_node(7, &node7));
    let updated_view = flat.get(7).unwrap();
    assert_eq!(updated_view.child_centroid(0, dim), &c(9.0)[..]);
    let updated_f16: Vec<u16> = c(9.0)
        .iter()
        .chain(c(2.0).iter())
        .map(|&x| f32_to_f16_bits(x))
        .collect();
    assert_eq!(updated_view.child_centroids_f16(), &updated_f16[..]);
    // Fanout change requires rebuild.
    node7.upsert_child(30, 1, &c(3.0), dim);
    assert!(!flat.upsert_node(7, &node7));
    map.insert(7, node7);
    flat.rebuild(&map);
    let rebuilt = flat.get(7).unwrap();
    assert_eq!(rebuilt.child_ids(), &[10, 20, 30]);
    assert_eq!(rebuilt.child_centroids_f16().len(), 3 * dim);
    assert_eq!(rebuilt.child_dense_indices(), &[u32::MAX, u32::MAX, u32::MAX]);
}

#[test]
fn test_flat_centroid_tree_f16_usable_guard() {
    use std::collections::HashMap;
    let dim = 4;
    let quantizer = RabitqQuantizer::new(dim, 42);
    let words = quantizer.num_words();
    let build_with = |scale: f32| {
        let c: Vec<f32> = (0..dim).map(|i| (i as f32 + 1.0) * scale).collect();
        let node = PackedInternalNode::from_children(
            1,
            None,
            &[(10, 5, &c)],
            dim,
            DistanceMetric::L2Squared,
        );
        let mut map: HashMap<u32, PackedInternalNode> = HashMap::new();
        map.insert(1, node);
        FlatCentroidTree::build(&map, dim, words)
    };
    assert!(build_with(1.0).f16_usable);
    assert!(!build_with(1e5).f16_usable);
    assert!(!build_with(1e-5).f16_usable);
    assert!(!build_with(f32::NAN).f16_usable);
    // An out-of-range upsert disables the f16 path until a rebuild.
    let mut flat = build_with(1.0);
    let far: Vec<f32> = vec![1e5; dim];
    let far_node = PackedInternalNode::from_children(
        1,
        None,
        &[(10, 5, &far)],
        dim,
        DistanceMetric::L2Squared,
    );
    assert!(flat.upsert_node(1, &far_node));
    assert!(!flat.f16_usable);
}

#[test]
fn test_flat_centroid_tree_multi_node_dim96_offsets() {
    use std::collections::HashMap;
    // dim=96 -> padded_dim=128 -> rabitq_words=2, so codes offsets (in words) and
    // per-child factor offsets (in padded slots) diverge after the first coded node.
    let dim = 96;
    let quantizer = RabitqQuantizer::new(dim, 42);
    let words = quantizer.num_words();
    assert_eq!(words, 2);
    let routing_ref = vec![0.25f32; dim];
    let mut map: HashMap<u32, PackedInternalNode> = HashMap::new();
    // Three coded internal nodes with non-multiple-of-8 fanouts (9 -> padded 16).
    for node_id in [3u32, 7, 11] {
        let children: Vec<(u32, u64, Vec<f32>)> = (0..9)
            .map(|i| {
                let seed = (node_id * 100 + i) as f32 * 0.01;
                let cent: Vec<f32> = (0..dim).map(|d| seed + d as f32 * 0.001).collect();
                (1000 + node_id * 100 + i, 5, cent)
            })
            .collect();
        let refs: Vec<(u32, u64, &[f32])> = children
            .iter()
            .map(|(id, sub, c)| (*id, *sub, c.as_slice()))
            .collect();
        let mut node = PackedInternalNode::from_children(
            1,
            Some(1),
            &refs,
            dim,
            DistanceMetric::L2Squared,
        );
        node.rebuild_child_codes(&quantizer, &routing_ref, dim);
        assert!(node.has_rabitq_codes());
        map.insert(node_id, node);
    }
    let mut flat = FlatCentroidTree::build(&map, dim, words);
    assert_eq!(flat.node_count(), 3);
    for (&node_id, src) in &map {
        let view = flat.get(node_id).expect("node in flat arena");
        assert_eq!(view.child_ids(), &src.child_ids[..], "node {node_id}");
        assert_eq!(
            view.child_codes_bytes().as_ref(),
            src.child_codes_bytes().as_ref(),
            "node {node_id} codes"
        );
        assert_eq!(
            view.child_code_popcounts_bytes().as_ref(),
            src.child_code_popcounts_bytes().as_ref(),
            "node {node_id} popcounts"
        );
        assert_eq!(
            view.child_res_norm_sqs_bytes().as_ref(),
            src.child_res_norm_sqs_bytes().as_ref(),
            "node {node_id} res_norm_sqs"
        );
        assert_eq!(
            view.child_scales_bytes().as_ref(),
            src.child_scales_bytes().as_ref(),
            "node {node_id} scales"
        );
        for i in 0..src.child_ids.len() {
            assert_eq!(
                view.child_centroid(i, dim),
                src.child_centroid(i, dim),
                "node {node_id} centroid {i}"
            );
        }
    }
    // Same-fanout upsert on the middle node must only touch its padded range.
    let mut updated = map[&7].clone();
    for c in updated.child_centroids.iter_mut() {
        *c += 10.0;
    }
    updated.rebuild_child_codes(&quantizer, &routing_ref, dim);
    assert!(flat.upsert_node(7, &updated));
    for &node_id in &[3u32, 11] {
        let view = flat.get(node_id).unwrap();
        let src = &map[&node_id];
        assert_eq!(
            view.child_scales_bytes().as_ref(),
            src.child_scales_bytes().as_ref(),
            "neighbour node {node_id} corrupted by upsert"
        );
    }
    let view = flat.get(7).unwrap();
    assert_eq!(
        view.child_scales_bytes().as_ref(),
        updated.child_scales_bytes().as_ref()
    );
    assert_eq!(
        view.child_codes_bytes().as_ref(),
        updated.child_codes_bytes().as_ref()
    );
}

#[test]
fn test_f16_conversion_roundtrip() {
    for v in [0.0f32, -0.0, 1.0, -1.0, 0.1, -0.1, std::f32::consts::PI, 65504.0, 1e-4, -2.5e-3, 100.0] {
        let back = f16_bits_to_f32(f32_to_f16_bits(v));
        let tol = (v.abs() * 0.001).max(1e-6);
        assert!((back - v).abs() <= tol, "{v} -> {back}");
    }
    assert_eq!(f32_to_f16_bits(0.0), 0);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0x0000), 0.0);
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    // Subnormal binary16 values decode to the right magnitude.
    let tiny = f16_bits_to_f32(0x0001);
    assert!(tiny > 0.0 && tiny < 1e-4, "subnormal decode {tiny}");
    let back = f32_to_f16_bits(tiny);
    assert_eq!(back, 0x0001);
}

#[test]
fn test_centroid_graph_degree_bound_and_sidecar_roundtrip() {
    use izzydb_core::config::NodeId;
    let dim = 8;
    let mut rng = {
        use rand::rngs::SmallRng;
        use rand::SeedableRng;
        SmallRng::seed_from_u64(11)
    };
    use rand::Rng;
    let n = 200usize;
    let ids: Vec<NodeId> = (1..=n as NodeId).collect();
    let mut flat: Vec<f32> = Vec::new();
    for _ in 0..n {
        for _ in 0..dim {
            flat.push(rng.random_range(-2.0f32..2.0f32));
        }
    }
    // ef_build (128) >> degree (16): stored out-degree must still respect the bound.
    let graph = CentroidGraph::build(&ids, &flat, dim, DistanceMetric::L2Squared, 16, 128);
    assert_eq!(graph.neighbors.len(), n * 16);
    for i in 0..n {
        assert!(
            graph.neighbors_of(i).len() <= 16,
            "node {i} degree {} exceeds bound",
            graph.neighbors_of(i).len()
        );
        for &nb in graph.neighbors_of(i) {
            assert!((nb as usize) < n && nb as usize != i);
        }
    }
    // Sidecar encode/decode round-trip is exact.
    let bytes = graph.encode();
    let decoded = CentroidGraph::decode(&bytes).unwrap();
    assert_eq!(decoded.dim, dim);
    assert_eq!(decoded.degree, 16);
    assert_eq!(decoded.node_ids, graph.node_ids);
    assert_eq!(decoded.centroids_f16, graph.centroids_f16);
    assert_eq!(decoded.neighbors, graph.neighbors);
    // Corrupt inputs are rejected as CorruptedData.
    assert!(CentroidGraph::decode(&bytes[..bytes.len() - 1]).is_err());
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert!(CentroidGraph::decode(&bad).is_err());
}

#[test]
fn test_centroid_graph_nearest_recall() {
    use izzydb_core::config::NodeId;
    let dim = 8;
    let mut rng = {
        use rand::rngs::SmallRng;
        use rand::SeedableRng;
        SmallRng::seed_from_u64(5)
    };
    use rand::Rng;
    let n = 200usize;
    let ids: Vec<NodeId> = (1..=n as NodeId).collect();
    let mut flat: Vec<f32> = Vec::new();
    let mut centroids: Vec<Vec<f32>> = Vec::new();
    for _ in 0..n {
        let v: Vec<f32> = (0..dim).map(|_| rng.random_range(-2.0f32..2.0f32)).collect();
        flat.extend_from_slice(&v);
        centroids.push(v);
    }
    let graph = CentroidGraph::build(&ids, &flat, dim, DistanceMetric::L2Squared, 16, 64);
    assert_eq!(graph.len(), n);
    // Query at centroid 17: graph search must return it first.
    let q = centroids[16].clone();
    let hits = graph.search(&q, 10, 64, DistanceMetric::L2Squared);
    assert_eq!(hits.len(), 10);
    assert_eq!(hits[0].0, 17);
    // Centroids are scored from their f16 expansions, so the self-distance is
    // near-zero (f16 rounding) rather than exactly zero.
    assert!(hits[0].1 < 1e-3, "self distance {}", hits[0].1);
    // Brute-force overlap for a random query.
    let q2: Vec<f32> = (0..dim).map(|_| rng.random_range(-2.0f32..2.0f32)).collect();
    let mut exact: Vec<(NodeId, f32)> = ids
        .iter()
        .zip(centroids.iter())
        .map(|(&id, c)| (id, izzydb_core::metric::l2_squared(&q2, c)))
        .collect();
    exact.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let exact_ids: std::collections::HashSet<NodeId> = exact[..10].iter().map(|&(id, _)| id).collect();
    let got = graph.search(&q2, 10, 128, DistanceMetric::L2Squared);
    let overlap = got.iter().filter(|(id, _)| exact_ids.contains(id)).count();
    assert!(overlap >= 8, "graph recall@10 {overlap}/10 too low");
}
