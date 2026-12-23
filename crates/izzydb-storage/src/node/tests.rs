use izzydb_core::config::{DistanceMetric, RowId, VectorStorageDtype};
use izzydb_core::simd::{f16_bits_to_f32, f32_to_f16_bits, f32_to_f16_bits_ceil};
use izzydb_rabitq::RabitqQuantizer;

use super::*;

fn assert_leaf_roundtrip(
    leaf: &PackedLeafNode,
    decoded: &PackedLeafNode,
    bytes: &[u8],
    dim: usize,
    padded_dim: usize,
    words: usize,
) {
    let view = LeafNodeView::parse(bytes, dim, padded_dim, words).unwrap();
    assert_eq!(leaf.parent_id, decoded.parent_id);
    assert_eq!(leaf.slot_cap, decoded.slot_cap);
    assert_eq!(leaf.live_count, decoded.live_count);
    assert_eq!(leaf.stale_hint, decoded.stale_hint);
    assert_eq!(leaf.live_mask, decoded.live_mask);
    assert_eq!(leaf.row_ids, decoded.row_ids);
    assert_eq!(leaf.codes, decoded.codes);
    assert_eq!(leaf.ex_codes, decoded.ex_codes);
    assert_eq!(leaf.attr_block, decoded.attr_block);
    if view.factors_f32() {
        assert_eq!(leaf.res_norm_sqs, decoded.res_norm_sqs);
        assert_eq!(leaf.scales, decoded.scales);
        assert_eq!(leaf.ex_scales, decoded.ex_scales);
    } else {
        let to_f16 = |v: &[f32]| -> Vec<f32> {
            v.iter().map(|&x| f16_bits_to_f32(f32_to_f16_bits(x))).collect()
        };
        assert_eq!(decoded.res_norm_sqs, to_f16(&leaf.res_norm_sqs));
        assert_eq!(decoded.scales, to_f16(&leaf.scales));
        assert_eq!(decoded.ex_scales, to_f16(&leaf.ex_scales));
    }
    if view.centroids_f32() {
        assert_eq!(leaf.centroid, decoded.centroid);
        assert_eq!(leaf.rotated_centroid, decoded.rotated_centroid);
    } else {
        let to_f16 = |v: &[f32]| -> Vec<f32> {
            v.iter().map(|&x| f16_bits_to_f32(f32_to_f16_bits(x))).collect()
        };
        assert_eq!(decoded.centroid, to_f16(&leaf.centroid));
        assert_eq!(decoded.rotated_centroid, to_f16(&leaf.rotated_centroid));
    }
}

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

    assert_eq!(
        leaf.upsert_entry(r30, None, 1.5, 2.0, &[0xAA], None, 0.0, 1, words),
        0
    );
    assert_eq!(
        leaf.upsert_entry(r10, None, 0.5, 1.0, &[0x11], None, 0.0, 1, words),
        1
    );
    assert_eq!(
        leaf.upsert_entry(r20, None, 2.5, 3.0, &[0x55], None, 0.0, 1, words),
        2
    );
    assert_eq!(leaf.slot_cap, 3);
    assert_eq!(leaf.live_count, 3);

    let bytes = leaf.encode(dim, padded_dim, words);
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(leaf, decoded);

    // Removing slot 1 (r10) keeps slot 0 (r30) and slot 2 (r20) untouched!
    assert_eq!(leaf.remove_entry(r10, Some(1), 1, words), Some(1));
    assert_eq!(leaf.live_count, 2);
    assert_eq!(leaf.slot_cap, 3);
    assert!(!leaf.is_live(1));
    assert!(leaf.is_live(0));
    assert!(leaf.is_live(2));
    assert_eq!(leaf.row_id(0), r30);
    assert_eq!(leaf.row_id(2), r20);

    // Next insert reuses free slot 1!
    assert_eq!(
        leaf.upsert_entry(r40, None, 3.5, 4.0, &[0xFF], None, 0.0, 1, words),
        1
    );
    assert_eq!(leaf.live_count, 3);
    assert_eq!(leaf.slot_cap, 3);
    assert_eq!(leaf.row_id(1), r40);

    // Multi-word test
    let words2 = 3;
    let mut leaf2 = PackedLeafNode::empty(None, dim, 192);
    let s2 = leaf2.upsert_entry(RowId::new(0, 2), None, 1.0, 1.0, &[1, 2, 3], None, 0.0, 1, words2);
    let s4 = leaf2.upsert_entry(RowId::new(0, 4), None, 2.0, 2.0, &[4, 5, 6], None, 0.0, 1, words2);
    let s1 = leaf2.upsert_entry(RowId::new(0, 1), None, 3.0, 3.0, &[7, 8, 9], None, 0.0, 1, words2);
    let s3 = leaf2.upsert_entry(RowId::new(0, 3), None, 4.0, 4.0, &[10, 11, 12], None, 0.0, 1, words2);
    assert_eq!((s2, s4, s1, s3), (0, 1, 2, 3));
    assert_eq!(leaf2.entry_code_word(2, 1, words2), 8);
    assert_eq!(leaf2.entry_code_word(3, 2, words2), 12);
    let bytes2 = leaf2.encode(dim, 192, words2);
    assert_eq!(
        PackedLeafNode::decode(&bytes2, dim, 192, words2).unwrap(),
        leaf2
    );
}

#[test]
fn test_ann_meta_roundtrip_and_rejects_legacy_lengths() {
    for (dtype, bits) in [
        (VectorStorageDtype::F32, 1),
        (VectorStorageDtype::F32, 2),
        (VectorStorageDtype::F16, 1),
        (VectorStorageDtype::F16, 2),
    ] {
        let meta = AnnMeta {
            root_id: 1,
            root_level: 2,
            next_node_id: 99,
            dim: 128,
            metric: DistanceMetric::Cosine,
            num_vectors: 1000,
            rabitq_seed: 42,
            rabitq_bits: bits,
            stale_rows: 17,
            vacuum_epoch: 3,
            vacuum_cursor: 55,
            num_leaf_entries: 1700,
            max_replicas: 3,
            vector_dtype: dtype,
        };
        let enc = meta.encode();
        assert_eq!(enc.len(), 61);
        assert_eq!(AnnMeta::decode(&enc).unwrap(), meta);
    }
    // Legacy 51-byte v1 and 60-byte pre-dtype blobs are rejected.
    assert!(AnnMeta::decode(&[0u8; 51]).is_err());
    assert!(AnnMeta::decode(&[0u8; 60]).is_err());
    // Unknown vector dtype byte is rejected.
    let mut bad = AnnMeta {
        root_id: 1,
        root_level: 0,
        next_node_id: 2,
        dim: 8,
        metric: DistanceMetric::L2Squared,
        num_vectors: 0,
        rabitq_seed: 1,
        rabitq_bits: 1,
        stale_rows: 0,
        vacuum_epoch: 0,
        vacuum_cursor: 0,
        num_leaf_entries: 0,
        max_replicas: 1,
        vector_dtype: VectorStorageDtype::F32,
    }
    .encode();
    bad[60] = 9;
    assert!(AnnMeta::decode(&bad).is_err());
}

#[test]
fn test_packed_leaf_node_v5_fastscan_roundtrip_and_view() {
    let dim = 96;
    let quantizer = RabitqQuantizer::new(dim, 7);
    let padded_dim = quantizer.padded_dim();
    let words = quantizer.num_words();
    let centroid: Vec<f32> = (0..dim).map(|i| i as f32 * 0.01 + 0.5).collect();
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
        1,
    );
    let bytes = leaf.encode(dim, padded_dim, words);
    assert_eq!(bytes[20], LEAF_FORMAT_VERSION);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(view.format_version, LEAF_FORMAT_VERSION);
    assert_eq!(view.flags(), view.flags & 0x1E);
    assert!(view.flags() & LEAF_FLAG_ROW_IDS_RAW == 0);
    assert!(!view.factors_f32());
    assert!(!view.has_ex_codes());
    assert!(matches!(view.row_ids(), izzydb_rabitq::FastscanRowIds::CompactRuns { .. }));
    assert_eq!(view.codes_bytes.len(), n.div_ceil(32) * (padded_dim / 4) * 16);
    assert_eq!(view.f_errors_bytes.len(), view.padded_slots * 2);
    for (slot, row_id) in row_ids.iter().enumerate() {
        let stored = view.f_error(slot);
        let derived = izzydb_rabitq::error_factor_from_factors(
            leaf.res_norm_sqs[slot],
            leaf.scales[slot],
            padded_dim,
        );
        let expected = f16_bits_to_f32(f32_to_f16_bits_ceil(derived));
        assert_eq!(stored.to_bits(), expected.to_bits(), "slot {slot}");
        assert!(
            stored >= derived,
            "ceil f16 f_error {stored} < derived {derived} at slot {slot}"
        );
        assert_eq!(view.row_id(slot), *row_id);
    }
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_leaf_roundtrip(&leaf, &decoded, &bytes, dim, padded_dim, words);

    // In-place update after decode round-trips through the transposed layout.
    let mut decoded = decoded;
    let new_code = vec![0xDEAD_BEEFu64; words];
    let slot = decoded.upsert_entry(
        RowId::new(2, 99),
        None,
        1.25,
        2.5,
        &new_code,
        None,
        0.0,
        1,
        words,
    ) as usize;
    assert_eq!(slot, n);
    let bytes2 = decoded.encode(dim, padded_dim, words);
    let decoded2 = PackedLeafNode::decode(&bytes2, dim, padded_dim, words).unwrap();
    assert_eq!(decoded, decoded2);
    let slot = decoded2.find_slot(RowId::new(2, 99)).unwrap();
    for (w, &want) in new_code.iter().enumerate() {
        assert_eq!(decoded2.entry_code_word(slot, w, words), want);
    }
}

#[test]
fn test_packed_leaf_node_v5_raw_row_ids_and_run_limit_fallback() {
    let dim = 4;
    let padded_dim = 64;
    let words = 1;
    let quantizer = RabitqQuantizer::new(dim, 3);
    let mut scratch = izzydb_rabitq::EncodeScratch::default();
    let centroid = vec![0.5f32; dim];
    let flat: Vec<f32> = (0..4 * dim).map(|i| i as f32 * 0.25).collect();

    // local >= 65536 forces raw u64 row_ids.
    let high_local: Vec<RowId> = (0..4u32).map(|i| RowId::new(2, 70_000 + i)).collect();
    let leaf = PackedLeafNode::from_entries(
        None,
        centroid.clone(),
        &high_local,
        &flat,
        &quantizer,
        dim,
        &mut scratch,
        1,
    );
    let bytes = leaf.encode(dim, padded_dim, words);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert!(view.flags() & LEAF_FLAG_ROW_IDS_RAW != 0);
    assert!(matches!(view.row_ids(), izzydb_rabitq::FastscanRowIds::RawU64(_)));
    for (slot, &row) in high_local.iter().enumerate() {
        assert_eq!(view.row_id(slot), row);
    }
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(decoded.row_ids[..4], high_local.iter().map(|r| r.raw()).collect::<Vec<_>>());

    // Alternating segments produce one run per slot (> padded_slots / 4) -> raw fallback.
    let alternating: Vec<RowId> = (0..8u32).map(|i| RowId::new(i, i)).collect();
    let flat8: Vec<f32> = (0..8 * dim).map(|i| i as f32 * 0.125).collect();
    let leaf2 = PackedLeafNode::from_entries(
        None,
        centroid,
        &alternating,
        &flat8,
        &quantizer,
        dim,
        &mut scratch,
        1,
    );
    let bytes2 = leaf2.encode(dim, padded_dim, words);
    let view2 = LeafNodeView::parse(&bytes2, dim, padded_dim, words).unwrap();
    assert!(view2.flags() & LEAF_FLAG_ROW_IDS_RAW != 0);
    assert_eq!(view2.row_id(7), alternating[7]);
}

#[test]
fn test_packed_leaf_node_v5_factor_and_centroid_f32_fallbacks() {
    let dim = 5;
    let padded_dim = 64;
    let words = 1;
    let quantizer = RabitqQuantizer::new(dim, 5);
    let mut scratch = izzydb_rabitq::EncodeScratch::default();
    let row_ids = [RowId::new(0, 1), RowId::new(0, 2)];
    let flat = [0.25f32; 10];

    let mut leaf = PackedLeafNode::from_entries(
        None,
        vec![1.0f32; dim],
        &row_ids,
        &flat,
        &quantizer,
        dim,
        &mut scratch,
        1,
    );
    leaf.res_norm_sqs[0] = 70_000.0;
    let bytes = leaf.encode(dim, padded_dim, words);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert!(view.factors_f32());
    assert!(!view.centroids_f32());
    assert_eq!(view.res_norm_sq(0), 70_000.0);
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_leaf_roundtrip(&leaf, &decoded, &bytes, dim, padded_dim, words);

    // Out-of-range and tiny non-zero centroid components force f32 centroids.
    for bad_centroid in [1e5f32, 1e-6f32, f32::NAN] {
        let mut l = PackedLeafNode::empty(None, dim, padded_dim);
        l.centroid = vec![bad_centroid; dim];
        l.rotated_centroid = vec![0.5; padded_dim];
        l.reset_and_encode(&row_ids, &flat, &quantizer, dim, &mut scratch, 1);
        l.centroid[0] = bad_centroid;
        let b = l.encode(dim, padded_dim, words);
        let v = LeafNodeView::parse(&b, dim, padded_dim, words).unwrap();
        assert!(v.centroids_f32(), "centroid {bad_centroid} must fall back to f32");
        let d = PackedLeafNode::decode(&b, dim, padded_dim, words).unwrap();
        if bad_centroid.is_nan() {
            assert!(d.centroid[0].is_nan());
        } else {
            assert_eq!(d.centroid[0].to_bits(), bad_centroid.to_bits());
        }
    }
}

#[test]
fn test_packed_leaf_node_v5_two_bit_ex_codes_roundtrip() {
    let dim = 96;
    let quantizer = RabitqQuantizer::new(dim, 11);
    let padded_dim = quantizer.padded_dim();
    let words = quantizer.num_words();
    let centroid: Vec<f32> = (0..dim).map(|i| (i as f32).sin() * 0.5 + 0.25).collect();
    let n = 19usize;
    let row_ids: Vec<RowId> = (0..n as u32).map(|i| RowId::new(1, i * 5)).collect();
    let mut flat = Vec::with_capacity(n * dim);
    let mut scratch = izzydb_rabitq::EncodeScratch::default();
    for r in 0..n {
        for (d, &c) in centroid.iter().enumerate() {
            flat.push(c + ((r * 13 + d * 5) % 9) as f32 * 0.04 - 0.16);
        }
    }
    let leaf = PackedLeafNode::from_entries(
        Some(8),
        centroid.clone(),
        &row_ids,
        &flat,
        &quantizer,
        dim,
        &mut scratch,
        2,
    );
    assert!(!leaf.ex_codes.is_empty());
    assert_eq!(leaf.ex_codes.len(), leaf.slot_cap.next_multiple_of(8) * words);
    assert_eq!(leaf.ex_scales.len(), leaf.slot_cap.next_multiple_of(8));

    let bytes = leaf.encode(dim, padded_dim, words);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert!(view.has_ex_codes());
    let decoded = PackedLeafNode::decode(&bytes, dim, padded_dim, words).unwrap();
    assert_leaf_roundtrip(&leaf, &decoded, &bytes, dim, padded_dim, words);

    // Per-slot helper extraction matches the in-memory codes.
    let mut c1 = vec![0u64; words];
    let mut ex = vec![0u64; words];
    for slot in 0..n {
        view.slot_code_words_into(slot, &mut c1);
        view.ex_code_words_into(slot, words, &mut ex);
        for w in 0..words {
            assert_eq!(c1[w], leaf.entry_code_word(slot, w, words));
            assert_eq!(ex[w], leaf.entry_ex_code_word(slot, w, words));
        }
        assert_eq!(view.ex_scale(slot), decoded.ex_scales[slot]);
    }

    // Online 2-bit upsert and slot removal keep the extension arrays aligned.
    let mut online = decoded.clone();
    let new_code = vec![0x1234_5678_9ABC_DEF0u64; words];
    let new_ex = vec![0x0F0F_0F0F_0F0F_0F0Fu64; words];
    let new_slot = online.upsert_entry(
        RowId::new(3, 7),
        None,
        1.5,
        2.0,
        &new_code,
        Some(&new_ex),
        0.75,
        2,
        words,
    ) as usize;
    assert_eq!(new_slot, n);
    for w in 0..words {
        assert_eq!(online.entry_code_word(new_slot, w, words), new_code[w]);
        assert_eq!(online.entry_ex_code_word(new_slot, w, words), new_ex[w]);
    }
    let bytes3 = online.encode(dim, padded_dim, words);
    let decoded3 = PackedLeafNode::decode(&bytes3, dim, padded_dim, words).unwrap();
    for (w, &expected) in new_ex.iter().enumerate() {
        assert_eq!(decoded3.entry_ex_code_word(new_slot, w, words), expected);
    }
    let mut shrunk = decoded3.clone();
    shrunk.remove_slot(new_slot, 2, words);
    assert_eq!(shrunk.ex_scales[new_slot], 0.0);
    for w in 0..words {
        assert_eq!(shrunk.entry_ex_code_word(new_slot, w, words), 0);
    }
    let bytes4 = shrunk.encode(dim, padded_dim, words);
    let view4 = LeafNodeView::parse(&bytes4, dim, padded_dim, words).unwrap();
    assert!(view4.has_ex_codes());

    // Re-encode from vectors preserves the 2-bit extension.
    let mut re = PackedLeafNode::empty(None, dim, padded_dim);
    let mut re_scratch = izzydb_rabitq::EncodeScratch::default();
    re.reset_and_encode(&row_ids, &flat, &quantizer, dim, &mut re_scratch, 2);
    let mut flat2 = flat.clone();
    for x in &mut flat2 {
        *x += 0.01;
    }
    re.re_encode_existing(&flat2, &quantizer, dim, &mut re_scratch, 2);
    assert_eq!(re.ex_codes.len(), re.slot_cap.next_multiple_of(8) * words);
    let re_bytes = re.encode(dim, padded_dim, words);
    let re_view = LeafNodeView::parse(&re_bytes, dim, padded_dim, words).unwrap();
    assert!(re_view.has_ex_codes());
    let re_decoded = PackedLeafNode::decode(&re_bytes, dim, padded_dim, words).unwrap();
    assert_leaf_roundtrip(&re, &re_decoded, &re_bytes, dim, padded_dim, words);
}

#[test]
fn test_leaf_view_code_words_branchless_matches_reference() {
    for padded_dim in [64usize, 128, 256] {
        let dim = 12;
        let words = padded_dim / 64;
        let n = 70usize; // 3 blocks of 32 slots: covers even/odd lanes and block tails
        let mut leaf = PackedLeafNode::empty(None, dim, padded_dim);
        let mut expected_codes = Vec::with_capacity(n);
        let mut expected_ex = Vec::with_capacity(n);
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ padded_dim as u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for slot in 0..n {
            let mut code = vec![0u64; words];
            let mut ex = vec![0u64; words];
            for w in 0..words {
                code[w] = match slot % 5 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 0xAAAA_AAAA_AAAA_AAAA,
                    _ => next(),
                };
                ex[w] = next();
            }
            leaf.upsert_entry(
                RowId::new(0, slot as u32),
                None,
                1.0,
                1.0,
                &code,
                Some(&ex),
                0.5,
                2,
                words,
            );
            expected_codes.push(code);
            expected_ex.push(ex);
        }
        let bytes = leaf.encode(dim, padded_dim, words);
        let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
        assert!(view.has_ex_codes());
        let groups = padded_dim / 4;
        let mut c1 = vec![0u64; words];
        let mut ex_buf = vec![0u64; words];
        for slot in 0..n {
            // Poison buffers to prove every word is overwritten.
            c1.fill(u64::MAX);
            ex_buf.fill(u64::MAX);
            view.slot_code_words_into(slot, &mut c1);
            view.ex_code_words_into(slot, words, &mut ex_buf);
            // Bit-by-bit reference over the serialized transposed codes.
            let mut reference = vec![0u64; words];
            let block = slot / 32;
            let lane = slot % 32;
            let byte_in_block = lane / 2;
            let shift = if lane % 2 == 0 { 0u8 } else { 4u8 };
            let base = block * groups * 16;
            for s in 0..groups {
                let mut nib =
                    (view.codes_bytes[base + s * 16 + byte_in_block] >> shift) & 0x0F;
                while nib != 0 {
                    let j = nib.trailing_zeros() as usize;
                    nib &= nib - 1;
                    let d = s * 4 + j;
                    reference[d / 64] |= 1u64 << (d % 64);
                }
            }
            assert_eq!(c1, reference, "padded_dim={padded_dim} slot={slot}");
            assert_eq!(
                c1, expected_codes[slot],
                "padded_dim={padded_dim} slot={slot}"
            );
            assert_eq!(
                ex_buf, expected_ex[slot],
                "padded_dim={padded_dim} slot={slot}"
            );
        }
    }

    // 1-bit leaf without extension codes zeroes a previously non-zero buffer.
    let dim = 12;
    let padded_dim = 64usize;
    let words = 1usize;
    let mut leaf = PackedLeafNode::empty(None, dim, padded_dim);
    leaf.upsert_entry(
        RowId::new(0, 0),
        None,
        1.0,
        1.0,
        &[0x0123_4567_89AB_CDEF],
        None,
        0.0,
        1,
        words,
    );
    let bytes = leaf.encode(dim, padded_dim, words);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert!(!view.has_ex_codes());
    let mut ex_buf = vec![u64::MAX; words];
    view.ex_code_words_into(0, words, &mut ex_buf);
    assert_eq!(ex_buf, vec![0u64; words]);
}

#[test]
fn test_packed_leaf_node_rejects_legacy_versions() {
    let dim = 4;
    let padded_dim = 64;
    let words = 1;
    for legacy_version in [3u8, 4u8] {
        let mut bytes = PackedLeafNode::empty(None, dim, padded_dim).encode(dim, padded_dim, words);
        bytes[20] = legacy_version;
        assert!(
            LeafNodeView::parse(&bytes, dim, padded_dim, words).is_err(),
            "legacy leaf v{legacy_version} must be rejected"
        );
    }
    // Null-compact flag on a zero-slot leaf is rejected (empty leaves must stay raw).
    let leaf = PackedLeafNode::empty(None, dim, padded_dim);
    let mut bytes = leaf.encode(dim, padded_dim, words);
    bytes[1] &= !LEAF_FLAG_ROW_IDS_RAW;
    assert!(LeafNodeView::parse(&bytes, dim, padded_dim, words).is_err());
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
