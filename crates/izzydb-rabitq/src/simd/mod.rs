//! SIMD-accelerated RaBitQ leaf scoring across AVX-512, x86 POPCNT, NEON, and scalar backends.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64;
mod scalar;
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86;

use crate::quantizer::QuantizedQueryMeta;
use izzydb_core::config::{DistanceMetric, DocId};

pub const METRIC_L2: u8 = DistanceMetric::L2Squared as u8;
pub const METRIC_COSINE: u8 = DistanceMetric::Cosine as u8;
pub const METRIC_DOT: u8 = DistanceMetric::DotProduct as u8;

/// Candidate scored during Stage 1 RaBitQ leaf scanning.
#[derive(Debug, Clone, Copy)]
pub struct LeafCandidate {
    pub doc_id: DocId,
    pub dist: f32,
}

/// Parameters needed to batch-score a packed leaf node using RaBitQ bitwise popcount.
///
/// `codes_bytes` is laid out in 8-entry SIMD tiles:
/// `tile = slot / 8`, `lane = slot % 8`, word `w` of `slot` is at
/// `((tile * rabitq_words + w) * 8 + lane) * 8`.
/// `doc_ids_bytes`, `code_popcounts_bytes`, `res_norm_sqs_bytes`, and `scales_bytes`
/// are padded to `slot_cap.next_multiple_of(8)` entries so SIMD loops never read out of bounds.
pub struct RabitqLeafScoreParams<'a> {
    pub slot_cap: usize,
    pub rabitq_words: usize,
    pub popcount_u32: bool,
    pub doc_ids_bytes: &'a [u8],
    pub codes_bytes: &'a [u8],
    pub code_popcounts_bytes: &'a [u8],
    pub res_norm_sqs_bytes: &'a [u8],
    pub scales_bytes: &'a [u8],
    pub q0: &'a [u64],
    pub q1: &'a [u64],
    pub q2: &'a [u64],
    pub q3: &'a [u64],
    pub vl: f32,
    pub delta: f32,
    pub sum_q: f32,
    pub inv_sqrt_padded_dim: f32,
    pub q_res_norm_sq: f32,
    pub zero_res_dist: f32,
    pub metric: DistanceMetric,
}

/// Score all `slot_cap` vectors in a packed leaf and append [`LeafCandidate`]s to `out`.
pub fn score_leaf_rabitq(params: &RabitqLeafScoreParams<'_>, out: &mut Vec<LeafCandidate>) {
    score_leaf_rabitq_masked(params, None, out);
}

/// Score matching entries in a packed leaf (where bit `slot` in `allowed_slots` is set, or all entries
/// in `0..slot_cap` when `allowed_slots` is `None`) and append [`LeafCandidate`]s to `out`.
pub fn score_leaf_rabitq_masked(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: Option<&[u64]>,
    out: &mut Vec<LeafCandidate>,
) {
    if params.slot_cap == 0 {
        return;
    }
    if let Some(mask) = allowed_slots {
        debug_assert!(mask.len() * 64 >= params.slot_cap);
        if mask.iter().all(|&w| w == 0) {
            return;
        }
        dispatch_score_leaf::<true>(params, mask, out);
    } else {
        dispatch_score_leaf::<false>(params, &[], out);
    }
}

#[inline]
fn dispatch_score_leaf<const MASKED: bool>(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<LeafCandidate>,
) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vpopcntdq")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            // Safety: runtime-checked AVX-512F + VPOPCNTDQ + AVX2 + FMA; slices validated by caller.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::score_leaf_avx512::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        x86::score_leaf_avx512::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        x86::score_leaf_avx512::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
        if is_x86_feature_detected!("popcnt") {
            // Safety: runtime-checked POPCNT.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::score_leaf_popcnt::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        x86::score_leaf_popcnt::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        x86::score_leaf_popcnt::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; slices validated by caller and unaligned byte loads are used.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        aarch64::score_leaf_neon::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        aarch64::score_leaf_neon::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        aarch64::score_leaf_neon::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
    }
    match params.metric {
        DistanceMetric::L2Squared => {
            scalar::score_leaf_scalar::<METRIC_L2, MASKED>(params, allowed_slots, out)
        }
        DistanceMetric::Cosine => {
            scalar::score_leaf_scalar::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
        }
        DistanceMetric::DotProduct => {
            scalar::score_leaf_scalar::<METRIC_DOT, MASKED>(params, allowed_slots, out)
        }
    }
}

/// Score a single contiguous packed RaBitQ slot record
/// `[res_norm_sq: f32 LE][scale: f32 LE][popcnt: u32 LE][code: u64 LE * words]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn score_packed_slot_code<const METRIC: u8>(
    slot_bytes: &[u8],
    words: usize,
    q0: &[u64],
    q1: &[u64],
    q2: &[u64],
    q3: &[u64],
    vl: f32,
    delta: f32,
    sum_q: f32,
    inv_sqrt_padded_dim: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
) -> f32 {
    debug_assert_eq!(slot_bytes.len(), 12 + words * 8);
    let res_norm_sq = f32::from_le_bytes(slot_bytes[0..4].try_into().unwrap());
    if res_norm_sq == 0.0 && METRIC != METRIC_DOT {
        return zero_res_dist;
    }
    let scale = f32::from_le_bytes(slot_bytes[4..8].try_into().unwrap());
    if scale == 0.0 {
        return zero_res_dist;
    }
    let p_x = u32::from_le_bytes(slot_bytes[8..12].try_into().unwrap());
    let mut p0 = 0u32;
    let mut p1 = 0u32;
    let mut p2 = 0u32;
    let mut p3 = 0u32;
    let code_bytes = &slot_bytes[12..];
    for w in 0..words {
        let off = w * 8;
        let x = u64::from_le_bytes(code_bytes[off..off + 8].try_into().unwrap());
        p0 += (x & q0[w]).count_ones();
        p1 += (x & q1[w]).count_ones();
        p2 += (x & q2[w]).count_ones();
        p3 += (x & q3[w]).count_ones();
    }
    scalar::finish_rabitq_dist::<METRIC>(
        p_x,
        p0,
        p1,
        p2,
        p3,
        res_norm_sq,
        scale,
        vl,
        delta,
        sum_q,
        inv_sqrt_padded_dim,
        q_res_norm_sq,
        zero_res_dist,
    )
}

/// Score one packed 4-bit rotated slot record
/// `[res_norm_sq: f32 LE][vl: f32 LE][delta: f32 LE][nibbles: padded_dim / 2 B]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn score_packed_4bit_slot<const METRIC: u8>(
    slot_bytes: &[u8],
    q_even: &[i8],
    q_odd: &[i8],
    delta_q: f32,
    sum_rot_q: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
) -> f32 {
    debug_assert_eq!(slot_bytes.len(), 12 + q_even.len());
    debug_assert_eq!(q_even.len(), q_odd.len());
    let res_norm_sq = f32::from_le_bytes(slot_bytes[0..4].try_into().unwrap());
    if res_norm_sq.is_nan() {
        return f32::NAN;
    }
    let vl = f32::from_le_bytes(slot_bytes[4..8].try_into().unwrap());
    let delta_v = f32::from_le_bytes(slot_bytes[8..12].try_into().unwrap());
    if (res_norm_sq == 0.0 && METRIC != METRIC_DOT) || delta_v == 0.0 {
        return zero_res_dist;
    }
    let nibbles = &slot_bytes[12..];
    let mut ip_i32 = 0i32;
    for ((&b, &qe), &qo) in nibbles.iter().zip(q_even.iter()).zip(q_odd.iter()) {
        ip_i32 += ((b & 0x0F) as i32) * (qe as i32) + (((b >> 4) & 0x0F) as i32) * (qo as i32);
    }
    let est_r_dot_q = vl * sum_rot_q + (delta_v * delta_q) * (ip_i32 as f32);
    match METRIC {
        METRIC_L2 => (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0),
        METRIC_COSINE => (0.5 * (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0),
        _ => zero_res_dist - est_r_dot_q,
    }
}

/// Score a batch of `locals` inside a contiguous segment slab `slab` (`row_count * stride` bytes),
/// using AVX-512 VNNI + software prefetch when available.
#[allow(clippy::too_many_arguments)]
pub fn score_packed_4bit_batch(
    slab: &[u8],
    locals: &[u32],
    stride: usize,
    q_even: &[i8],
    q_odd: &[i8],
    delta_q: f32,
    sum_rot_q: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    metric: DistanceMetric,
    out_dists: &mut [f32],
) {
    debug_assert_eq!(locals.len(), out_dists.len());
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw") {
            unsafe {
                match metric {
                    DistanceMetric::L2Squared => x86::score_4bit_batch_avx512vnni::<METRIC_L2>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                    DistanceMetric::Cosine => x86::score_4bit_batch_avx512vnni::<METRIC_COSINE>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                    DistanceMetric::DotProduct => x86::score_4bit_batch_avx512vnni::<METRIC_DOT>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                }
            }
            return;
        }
    }
    match metric {
        DistanceMetric::L2Squared => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_L2>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
        DistanceMetric::Cosine => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_COSINE>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
        DistanceMetric::DotProduct => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_DOT>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
    }
}

/// Dispatch helper: vectorizes `pack_query_bits_into` via AVX-512F when supported (`num_words >= 1`).
/// Returns `Some(meta)` when handled by SIMD, or `None` to run the scalar fallback.
#[inline]
pub(crate) fn try_pack_query_bits_simd(
    rot_q: &[f32],
    planes: &mut [Vec<u64>; 4],
) -> Option<QuantizedQueryMeta> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if !rot_q.is_empty()
            && rot_q.len().is_multiple_of(64)
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
        {
            return Some(unsafe { x86::pack_query_bits_avx512(rot_q, planes) });
        }
    }
    None
}

/// Dispatch helper: vectorizes `pack_query_bits_from_diff_bytes_into` via AVX-512F when supported.
/// Returns `Some(meta)` when handled by SIMD, or `None` to run the scalar fallback.
#[inline]
pub(crate) fn try_pack_query_bits_diff_simd(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    rot_diff: &mut Vec<f32>,
    planes: &mut [Vec<u64>; 4],
) -> Option<QuantizedQueryMeta> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if !rot_q.is_empty()
            && rot_q.len().is_multiple_of(64)
            && rot_c_bytes.len() == rot_q.len() * 4
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
        {
            return Some(unsafe {
                x86::pack_query_bits_diff_avx512(rot_q, rot_c_bytes, rot_diff, planes)
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantizer::{
        EncodeScratch, QueryScratch, RabitqQuantizer, pack_query_bits_from_diff_bytes_into,
        pack_query_bits_into,
    };
    use izzydb_core::metric::{dot_product, l2_squared, prepare_vector};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_simd_leaf_scoring_matches_scalar_reference() {
        let mut rng = SmallRng::seed_from_u64(42);
        let dim = 128;
        let qtz = RabitqQuantizer::new(dim, 777);
        let words = qtz.num_words();

        for metric in [
            DistanceMetric::L2Squared,
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
        ] {
            let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let c = prepare_vector(&raw_c, dim, metric).unwrap();
            let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let q = prepare_vector(&raw_q, dim, metric).unwrap();

            let rotated_c = qtz.rotate_new(&c);
            let rotated_c_bytes: Vec<u8> = rotated_c.iter().flat_map(|x| x.to_le_bytes()).collect();

            let n = 19usize;
            let padded_n = n.next_multiple_of(8);
            let mut scratch_enc = EncodeScratch::default();
            let mut entries = Vec::with_capacity(n);
            let mut doc_ids = vec![0u64; padded_n];
            let mut res_norm_sqs = vec![0.0f32; padded_n];
            let mut scales = vec![0.0f32; padded_n];
            let mut popcounts = vec![0u16; padded_n];
            let mut tiled_codes = vec![0u64; padded_n * words];

            for idx in 0..n {
                let doc_id = (idx as u64) * 10 + 1;
                let x = if idx == 5 {
                    c.clone()
                } else {
                    let raw_x: Vec<f32> =
                        c.iter().map(|&v| v + rng.random_range(-0.3..0.3)).collect();
                    prepare_vector(&raw_x, dim, metric).unwrap()
                };
                let mut code = vec![0u64; words];
                let (res_norm_sq, scale, popcnt) =
                    qtz.encode_into_with_popcnt(&x, &c, &mut scratch_enc, &mut code);
                doc_ids[idx] = doc_id;
                res_norm_sqs[idx] = res_norm_sq;
                scales[idx] = scale;
                popcounts[idx] = popcnt as u16;
                let tile = idx / 8;
                let lane = idx % 8;
                for (w, &word) in code.iter().enumerate() {
                    tiled_codes[(tile * words + w) * 8 + lane] = word;
                }
                entries.push((doc_id, res_norm_sq, scale, code));
            }

            let doc_ids_bytes: Vec<u8> = doc_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let codes_bytes: Vec<u8> = tiled_codes.iter().flat_map(|v| v.to_le_bytes()).collect();
            let pop_bytes: Vec<u8> = popcounts.iter().flat_map(|v| v.to_le_bytes()).collect();
            let res_norm_sqs_bytes: Vec<u8> =
                res_norm_sqs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();

            let mut q_scratch = QueryScratch::new(qtz.padded_dim(), words);
            qtz.rotate_into(&q, &mut q_scratch.rot_q);

            let (q_res_norm_sq, zero_res_dist, q_meta) = match metric {
                DistanceMetric::L2Squared => {
                    let d2 = l2_squared(&q, &c);
                    let meta = pack_query_bits_from_diff_bytes_into(
                        &q_scratch.rot_q,
                        &rotated_c_bytes,
                        &mut q_scratch.rot_diff,
                        &mut q_scratch.planes,
                    );
                    (d2, d2, meta)
                }
                DistanceMetric::Cosine => {
                    let d2 = l2_squared(&q, &c);
                    let zero = (1.0 - dot_product(&q, &c)).max(0.0);
                    let meta = pack_query_bits_from_diff_bytes_into(
                        &q_scratch.rot_q,
                        &rotated_c_bytes,
                        &mut q_scratch.rot_diff,
                        &mut q_scratch.planes,
                    );
                    (d2, zero, meta)
                }
                DistanceMetric::DotProduct => {
                    let zero = -dot_product(&q, &c);
                    let meta = pack_query_bits_into(&q_scratch.rot_q, &mut q_scratch.planes);
                    (0.0, zero, meta)
                }
            };

            let mut simd_out = Vec::new();
            score_leaf_rabitq(
                &RabitqLeafScoreParams {
                    slot_cap: n,
                    rabitq_words: words,
                    popcount_u32: false,
                    doc_ids_bytes: &doc_ids_bytes,
                    codes_bytes: &codes_bytes,
                    code_popcounts_bytes: &pop_bytes,
                    res_norm_sqs_bytes: &res_norm_sqs_bytes,
                    scales_bytes: &scales_bytes,
                    q0: &q_scratch.planes[0],
                    q1: &q_scratch.planes[1],
                    q2: &q_scratch.planes[2],
                    q3: &q_scratch.planes[3],
                    vl: q_meta.vl,
                    delta: q_meta.delta,
                    sum_q: q_meta.sum_q,
                    inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
                    q_res_norm_sq,
                    zero_res_dist,
                    metric,
                },
                &mut simd_out,
            );

            let dot_cache = if metric == DistanceMetric::DotProduct {
                Some(qtz.prepare_dot_query(&q))
            } else {
                None
            };
            let ref_state = qtz.prepare_leaf_query(&q, &c, metric, dot_cache.as_ref());

            assert_eq!(simd_out.len(), entries.len());
            for (cand, &(doc_id, res_norm_sq, scale, ref code)) in
                simd_out.iter().zip(entries.iter())
            {
                assert_eq!(cand.doc_id, doc_id);
                let ref_dist = ref_state.estimate_distance(res_norm_sq, scale, code);
                assert!(
                    (cand.dist - ref_dist).abs() < 1e-3,
                    "metric={metric:?}, doc={doc_id}: simd={} vs ref={ref_dist}",
                    cand.dist
                );
            }
            let mut masked_out = Vec::new();
            let mask: [u64; 1] = [(1u64 << 9) | (1u64 << 13) | (1u64 << 16) | (1u64 << 18)];
            score_leaf_rabitq_masked(
                &RabitqLeafScoreParams {
                    slot_cap: n,
                    rabitq_words: words,
                    popcount_u32: false,
                    doc_ids_bytes: &doc_ids_bytes,
                    codes_bytes: &codes_bytes,
                    code_popcounts_bytes: &pop_bytes,
                    res_norm_sqs_bytes: &res_norm_sqs_bytes,
                    scales_bytes: &scales_bytes,
                    q0: &q_scratch.planes[0],
                    q1: &q_scratch.planes[1],
                    q2: &q_scratch.planes[2],
                    q3: &q_scratch.planes[3],
                    vl: q_meta.vl,
                    delta: q_meta.delta,
                    sum_q: q_meta.sum_q,
                    inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
                    q_res_norm_sq,
                    zero_res_dist,
                    metric,
                },
                Some(&mask),
                &mut masked_out,
            );
            assert_eq!(masked_out.len(), 4);
            for (cand, slot) in masked_out.iter().zip([9usize, 13, 16, 18]) {
                assert_eq!(cand.doc_id, simd_out[slot].doc_id);
                assert!(
                    (cand.dist - simd_out[slot].dist).abs() < 1e-4,
                    "slot={slot}: masked={} vs unmasked={}",
                    cand.dist,
                    simd_out[slot].dist
                );
            }
        }
    }

    #[test]
    fn test_simd_leaf_scoring_multiword_mask_and_unaligned_slices() {
        let mut rng = SmallRng::seed_from_u64(99);
        let dim = 384;
        let qtz = RabitqQuantizer::new(dim, 1234);
        let words = qtz.num_words();

        let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let c = prepare_vector(&raw_c, dim, DistanceMetric::Cosine).unwrap();
        let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let q = prepare_vector(&raw_q, dim, DistanceMetric::Cosine).unwrap();
        let rotated_c = qtz.rotate_new(&c);
        let rotated_c_bytes: Vec<u8> = rotated_c.iter().flat_map(|x| x.to_le_bytes()).collect();

        let n = 70usize;
        let padded_n = n.next_multiple_of(8);
        let mut scratch_enc = EncodeScratch::default();
        let mut entries = Vec::with_capacity(n);
        let mut doc_ids = vec![0u64; padded_n];
        let mut res_norm_sqs = vec![0.0f32; padded_n];
        let mut scales = vec![0.0f32; padded_n];
        let mut popcounts = vec![0u16; padded_n];
        let mut tiled_codes = vec![0u64; padded_n * words];

        for idx in 0..n {
            let doc_id = (idx as u64) * 3 + 7;
            let raw_x: Vec<f32> = c.iter().map(|&v| v + rng.random_range(-0.3..0.3)).collect();
            let x = prepare_vector(&raw_x, dim, DistanceMetric::Cosine).unwrap();
            let mut code = vec![0u64; words];
            let (res_norm_sq, scale, popcnt) =
                qtz.encode_into_with_popcnt(&x, &c, &mut scratch_enc, &mut code);
            doc_ids[idx] = doc_id;
            res_norm_sqs[idx] = res_norm_sq;
            scales[idx] = scale;
            popcounts[idx] = popcnt as u16;
            let tile = idx / 8;
            let lane = idx % 8;
            for (w, &word) in code.iter().enumerate() {
                tiled_codes[(tile * words + w) * 8 + lane] = word;
            }
            entries.push((doc_id, res_norm_sq, scale, code));
        }

        let shift_bytes = |raw: Vec<u8>, shift: usize| -> Vec<u8> {
            let mut out = vec![0xA5u8; shift + raw.len() + 3];
            out[shift..shift + raw.len()].copy_from_slice(&raw);
            out
        };
        let doc_ids_buf = shift_bytes(doc_ids.iter().flat_map(|v| v.to_le_bytes()).collect(), 1);
        let codes_buf = shift_bytes(tiled_codes.iter().flat_map(|v| v.to_le_bytes()).collect(), 3);
        let pop_buf = shift_bytes(popcounts.iter().flat_map(|v| v.to_le_bytes()).collect(), 1);
        let res_buf = shift_bytes(
            res_norm_sqs.iter().flat_map(|v| v.to_le_bytes()).collect(),
            1,
        );
        let scales_buf = shift_bytes(scales.iter().flat_map(|v| v.to_le_bytes()).collect(), 2);

        let mut q_scratch = QueryScratch::new(qtz.padded_dim(), words);
        qtz.rotate_into(&q, &mut q_scratch.rot_q);
        let q_res_norm_sq = l2_squared(&q, &c);
        let zero_res_dist = (1.0 - dot_product(&q, &c)).max(0.0);
        let q_meta = pack_query_bits_from_diff_bytes_into(
            &q_scratch.rot_q,
            &rotated_c_bytes,
            &mut q_scratch.rot_diff,
            &mut q_scratch.planes,
        );

        let params = RabitqLeafScoreParams {
            slot_cap: n,
            rabitq_words: words,
            popcount_u32: false,
            doc_ids_bytes: &doc_ids_buf[1..1 + padded_n * 8],
            codes_bytes: &codes_buf[3..3 + padded_n * words * 8],
            code_popcounts_bytes: &pop_buf[1..1 + padded_n * 2],
            res_norm_sqs_bytes: &res_buf[1..1 + padded_n * 4],
            scales_bytes: &scales_buf[2..2 + padded_n * 4],
            q0: &q_scratch.planes[0],
            q1: &q_scratch.planes[1],
            q2: &q_scratch.planes[2],
            q3: &q_scratch.planes[3],
            vl: q_meta.vl,
            delta: q_meta.delta,
            sum_q: q_meta.sum_q,
            inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
            q_res_norm_sq,
            zero_res_dist,
            metric: DistanceMetric::Cosine,
        };

        let mut out = Vec::new();
        score_leaf_rabitq(&params, &mut out);
        assert_eq!(out.len(), n);

        let ref_state = qtz.prepare_leaf_query(&q, &c, DistanceMetric::Cosine, None);
        for (cand, &(doc_id, res_norm_sq, scale, ref code)) in out.iter().zip(entries.iter()) {
            assert_eq!(cand.doc_id, doc_id);
            let ref_dist = ref_state.estimate_distance(res_norm_sq, scale, code);
            assert!(
                (cand.dist - ref_dist).abs() < 1e-3,
                "doc={doc_id}: simd={} vs ref={ref_dist}",
                cand.dist
            );
        }

        let kept_slots = [4usize, 7, 63, 64, 67, 69];
        let mut mask = [0u64; 2];
        for &slot in &kept_slots {
            mask[slot / 64] |= 1u64 << (slot % 64);
        }
        let mut masked_out = Vec::new();
        score_leaf_rabitq_masked(&params, Some(&mask), &mut masked_out);
        assert_eq!(masked_out.len(), kept_slots.len());
        for (cand, &slot) in masked_out.iter().zip(kept_slots.iter()) {
            assert_eq!(cand.doc_id, out[slot].doc_id);
            assert!((cand.dist - out[slot].dist).abs() < 1e-6);
        }
    }
}
