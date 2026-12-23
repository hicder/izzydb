//! Leaf-scan microbenchmark: 8-wide popcount scoring vs. compact v5 32-wide Fastscan scoring.
//!
//! ```bash
//! cargo run --release -p izzydb-bench --bin fastscan_leaf_bench -- --dim 96 --leaf-size 512 --iters 2000
//! ```
//!
//! Builds one packed leaf per (dim, leaf_size) cell, then times:
//! 1. 8-wide popcount baseline: SIMD popcount scan over the in-memory tiled codes,
//!    materializing every slot (`score_leaf_rabitq_masked`);
//! 2. v5 Fastscan: 32-wide transposed-nibble LUT scan over the encoded compact leaf
//!    view (`score_leaf_fastscan_masked`), also materializing every slot;
//! 3. v5 Fastscan with register lower-bound pruning to a top-100 threshold
//!    (only surviving lanes are materialized);
//! 4. popcount pruning: full popcount scan + scalar `f_error` sqrt post-pass.
//!
//! Reports mean µs per leaf scan, speedups vs the 8-wide full scan and vs the
//! popcount pruned path, and surviving counts.

use std::time::Instant;

use izzydb::config::{DistanceMetric, RowId};
use izzydb::metric::l2_squared;
use izzydb::node::{LeafNodeView, PackedLeafNode};
use izzydb::rabitq::{
    EncodeScratch, FastscanLeafScoreParams, RabitqLeafScoreParams, RabitqQuantizer,
    error_factor_from_factors, pack_query_bits_into, pack_query_values, query_error_factor,
    score_leaf_fastscan_masked, score_leaf_rabitq_masked,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dim = arg_usize(&args, "--dim", 96);
    let leaf_size = arg_usize(&args, "--leaf-size", 512);
    let iters = arg_usize(&args, "--iters", 2000);
    let seed = 42u64;

    let mut rng = SmallRng::seed_from_u64(seed);
    let centroid: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0f32..1.0f32)).collect();
    let row_ids: Vec<RowId> = (0..leaf_size as u32).map(|i| RowId::new(0, i)).collect();
    let mut flat: Vec<f32> = Vec::with_capacity(leaf_size * dim);
    for _ in 0..leaf_size {
        for &c in &centroid {
            flat.push(c + rng.random_range(-0.3f32..0.3f32));
        }
    }
    let query: Vec<f32> = centroid
        .iter()
        .map(|&c| c + rng.random_range(-0.3f32..0.3f32))
        .collect();

    let quantizer = RabitqQuantizer::new(dim, seed);
    let padded_dim = quantizer.padded_dim();
    let words = quantizer.num_words();
    let mut scratch = EncodeScratch::default();
    let leaf = PackedLeafNode::from_entries(
        None,
        centroid.clone(),
        &row_ids,
        &flat,
        &quantizer,
        dim,
        &mut scratch,
        1,
    );
    // Encoded leaf is v5; the view exposes transposed codes + f16/f32 factors.
    let bytes = leaf.encode(dim, padded_dim, words);
    let view = LeafNodeView::parse(&bytes, dim, padded_dim, words).unwrap();
    assert_eq!(view.format_version, izzydb::node::LEAF_FORMAT_VERSION);

    // Query state.
    let mut rot_q = Vec::new();
    quantizer.rotate_into(&query, &mut rot_q);
    let rot_diff: Vec<f32> = rot_q
        .iter()
        .zip(leaf.rotated_centroid.iter())
        .map(|(q, c)| q - c)
        .collect();
    let mut planes = std::array::from_fn(|_| vec![0u64; words]);
    let meta = pack_query_bits_into(&rot_diff, &mut planes);
    let q_res_norm_sq = l2_squared(&query, &centroid);
    let g_error = query_error_factor(&rot_diff, q_res_norm_sq, padded_dim);
    let mut q_values = vec![0u8; padded_dim];
    let fastscan_meta = pack_query_values(&rot_diff, &mut q_values);
    assert!((fastscan_meta.vl - meta.vl).abs() < 1e-6);
    assert!((fastscan_meta.delta - meta.delta).abs() < 1e-6);

    // 8-wide popcount baseline params over the in-memory tiled layout (LE bytes).
    #[cfg(target_endian = "little")]
    let (v3_doc_bytes, v3_code_bytes, v3_pop_bytes, v3_res_bytes, v3_scale_bytes) = {
        let padded_slots = view.slot_cap.next_multiple_of(8);
        let mut pops = Vec::with_capacity(padded_slots);
        for slot in 0..padded_slots {
            let mut pc = 0u32;
            for w in 0..words {
                pc += leaf.entry_code_word(slot, w, words).count_ones();
            }
            pops.push(pc);
        }
        // Match the v5 leaf's stored (f16-decoded) factors for a tight estimate parity check.
        let res_stored: Vec<f32> = (0..padded_slots)
            .map(|slot| view.res_norm_sq(slot))
            .collect();
        let scale_stored: Vec<f32> = (0..padded_slots)
            .map(|slot| view.scale(slot))
            .collect();
        (
            leaf.row_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            leaf.codes.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            pops.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            res_stored
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            scale_stored
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    };
    #[cfg(target_endian = "little")]
    let v3_params = RabitqLeafScoreParams {
        slot_cap: view.slot_cap,
        rabitq_words: words,
        popcount_u32: true,
        doc_ids_bytes: &v3_doc_bytes,
        codes_bytes: &v3_code_bytes,
        code_popcounts_bytes: &v3_pop_bytes,
        res_norm_sqs_bytes: &v3_res_bytes,
        scales_bytes: &v3_scale_bytes,
        q0: &planes[0],
        q1: &planes[1],
        q2: &planes[2],
        q3: &planes[3],
        vl: meta.vl,
        delta: meta.delta,
        sum_q: meta.sum_q,
        inv_sqrt_padded_dim: quantizer.inv_sqrt_padded_dim(),
        q_res_norm_sq,
        zero_res_dist: q_res_norm_sq,
        metric: DistanceMetric::L2Squared,
    };

    let fastscan_params = FastscanLeafScoreParams {
        slot_cap: view.slot_cap,
        padded_dim,
        row_ids: view.row_ids(),
        codes_bytes: view.codes_bytes,
        res_norm_sqs_bytes: view.res_norm_sqs_bytes,
        scales_bytes: view.scales_bytes,
        f_errors_bytes: view.f_errors_bytes,
        factors_f16: !view.factors_f32(),
        q_values: &q_values,
        vl: fastscan_meta.vl,
        delta: fastscan_meta.delta,
        sum_q: fastscan_meta.sum_q,
        inv_sqrt_padded_dim: quantizer.inv_sqrt_padded_dim(),
        q_res_norm_sq,
        zero_res_dist: q_res_norm_sq,
        metric: DistanceMetric::L2Squared,
        g_error,
        prune_threshold: None,
    };

    #[cfg(target_endian = "little")]
    {
        let mut out: Vec<izzydb::rabitq::LeafCandidate> = Vec::new();
        let t0 = Instant::now();
        for _ in 0..iters {
            out.clear();
            score_leaf_rabitq_masked(&v3_params, None, &mut out);
        }
        let v3_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(out.len(), leaf_size);
        let v3_out = out.clone();

        let mut fast_out: Vec<izzydb::rabitq::LeafCandidate> = Vec::new();
        let t1 = Instant::now();
        for _ in 0..iters {
            fast_out.clear();
            score_leaf_fastscan_masked(&fastscan_params, None, &mut fast_out);
        }
        let v4_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(fast_out.len(), leaf_size);
        // Parity: v5 Fastscan estimates match popcount estimates slot-for-slot.
        for (a, b) in v3_out.iter().zip(fast_out.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert!(
                (a.dist - b.dist).abs() < 1e-3,
                "popcnt={} v5={}",
                a.dist,
                b.dist
            );
        }

        // Pruned v5 Fastscan: threshold = 100th smallest estimated distance.
        let target = 100usize.min(leaf_size);
        let mut dists: Vec<f32> = fast_out.iter().map(|c| c.dist).collect();
        dists.select_nth_unstable_by(target - 1, |a, b| a.total_cmp(b));
        let threshold = dists[target - 1];
        let pruned_params = FastscanLeafScoreParams {
            prune_threshold: Some(threshold),
            ..fastscan_params
        };
        let mut kept = 0usize;
        let t2 = Instant::now();
        for _ in 0..iters {
            fast_out.clear();
            score_leaf_fastscan_masked(&pruned_params, None, &mut fast_out);
            kept = fast_out.len();
        }
        let pruned_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Popcount pruning path: full popcount scan + scalar sqrt post-pass per
        // candidate (the round-1 approach the review measured at 3-4x slower).
        let read_f32 = |b: &[u8], slot: usize| {
            f32::from_le_bytes(b[slot * 4..slot * 4 + 4].try_into().unwrap())
        };
        let t3 = Instant::now();
        for _ in 0..iters {
            out.clear();
            score_leaf_rabitq_masked(&v3_params, None, &mut out);
            for (slot, cand) in out.iter_mut().enumerate() {
                let f = error_factor_from_factors(
                    read_f32(&v3_res_bytes, slot),
                    read_f32(&v3_scale_bytes, slot),
                    padded_dim,
                );
                cand.lower_bound = (cand.dist - 2.0 * f * g_error).max(0.0);
            }
        }
        let legacy_pruned_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "dim={dim} leaf_size={leaf_size} iters={iters} popcnt={v3_us:.1}us/leaf v5={v4_us:.1}us/leaf ({:.2}x) v5_pruned={pruned_us:.1}us/leaf popcnt+postpass_prune={legacy_pruned_us:.1}us/leaf ({:.2}x vs v5_pruned) kept={kept}/{leaf_size} ({:.1}%)",
            v3_us / v4_us,
            legacy_pruned_us / pruned_us,
            kept as f64 * 100.0 / leaf_size as f64
        );
    }
    #[cfg(not(target_endian = "little"))]
    {
        println!("fastscan_leaf_bench requires a little-endian target for the popcount baseline");
    }
}
