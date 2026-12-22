#[inline(always)]
fn read_popcount_scalar(params: &super::RabitqLeafScoreParams<'_>, slot: usize) -> u32 {
    if params.popcount_u32 {
        let off = slot * 4;
        u32::from_le_bytes(
            params.code_popcounts_bytes[off..off + 4]
                .try_into()
                .unwrap(),
        )
    } else {
        let off = slot * 2;
        u16::from_le_bytes([
            params.code_popcounts_bytes[off],
            params.code_popcounts_bytes[off + 1],
        ]) as u32
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn finish_rabitq_dist<const METRIC: u8>(
    p_x: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    res_norm_sq: f32,
    scale: f32,
    vl: f32,
    delta: f32,
    sum_q: f32,
    inv_sqrt_padded_dim: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
) -> f32 {
    let weighted_pop = (p0 + (p1 << 1) + (p2 << 2) + (p3 << 3)) as f32;
    let sum_x_q = vl * (p_x as f32) + delta * weighted_pop;
    let o_bar_dot_q = (2.0 * sum_x_q - sum_q) * inv_sqrt_padded_dim;
    let est_r_dot_q = scale * o_bar_dot_q;
    match METRIC {
        super::METRIC_L2 => (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0),
        super::METRIC_COSINE => (0.5 * (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0),
        _ => zero_res_dist - est_r_dot_q,
    }
}

#[inline(always)]
pub(super) fn score_single_entry_scalar<const METRIC: u8>(
    params: &super::RabitqLeafScoreParams<'_>,
    i: usize,
) -> super::LeafCandidate {
    let words = params.rabitq_words;
    let doc_id =
        u64::from_le_bytes(params.doc_ids_bytes[i * 8..(i + 1) * 8].try_into().unwrap());
    let res_norm_sq = f32::from_le_bytes(
        params.res_norm_sqs_bytes[i * 4..(i + 1) * 4]
            .try_into()
            .unwrap(),
    );
    let dist = if res_norm_sq == 0.0 {
        params.zero_res_dist
    } else {
        let scale =
            f32::from_le_bytes(params.scales_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        let p_x = read_popcount_scalar(params, i);
        let tile = i >> 3;
        let lane = i & 7;
        let tile_base = tile * words * 8 + lane;
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;
        let mut p3 = 0u32;
        for w in 0..words {
            let off = (tile_base + w * 8) * 8;
            let x = u64::from_le_bytes(params.codes_bytes[off..off + 8].try_into().unwrap());
            p0 += (x & params.q0[w]).count_ones();
            p1 += (x & params.q1[w]).count_ones();
            p2 += (x & params.q2[w]).count_ones();
            p3 += (x & params.q3[w]).count_ones();
        }
        finish_rabitq_dist::<METRIC>(
            p_x,
            p0,
            p1,
            p2,
            p3,
            res_norm_sq,
            scale,
            params.vl,
            params.delta,
            params.sum_q,
            params.inv_sqrt_padded_dim,
            params.q_res_norm_sq,
            params.zero_res_dist,
        )
    };
    super::LeafCandidate { doc_id, dist, lower_bound: dist }
}

#[inline]
pub(super) fn score_leaf_scalar<const METRIC: u8, const MASKED: bool>(
    params: &super::RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<super::LeafCandidate>,
) {
    let n = params.slot_cap;
    if !MASKED {
        out.reserve(n);
    }
    for i in 0..n {
        if !MASKED || ((allowed_slots[i / 64] >> (i % 64)) & 1 != 0) {
            out.push(score_single_entry_scalar::<METRIC>(params, i));
        }
    }
}

/// Read one little-endian `f32` SoA entry from a leaf byte slice.
#[inline(always)]
pub(super) fn read_f32_at(bytes: &[u8], slot: usize) -> f32 {
    f32::from_le_bytes(bytes[slot * 4..slot * 4 + 4].try_into().unwrap())
}

/// Finish one Fastscan slot estimate from its integer accumulators: returns
/// `(dist, lower_bound)` using the same estimator algebra as the v3 popcount kernels
/// plus the stored-`f_error` lower bound (`dist - err_scale * f_error * g_error`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn fastscan_slot_dist<const METRIC: u8>(
    params: &super::FastscanLeafScoreParams<'_>,
    slot: usize,
    weighted_pop: u32,
    p_x: u32,
) -> (f32, f32) {
    let res_norm_sq = read_f32_at(params.res_norm_sqs_bytes, slot);
    if res_norm_sq == 0.0 {
        return (params.zero_res_dist, params.zero_res_dist);
    }
    let scale = read_f32_at(params.scales_bytes, slot);
    let dist = finish_rabitq_dist::<METRIC>(
        p_x,
        weighted_pop,
        0,
        0,
        0,
        res_norm_sq,
        scale,
        params.vl,
        params.delta,
        params.sum_q,
        params.inv_sqrt_padded_dim,
        params.q_res_norm_sq,
        params.zero_res_dist,
    );
    // `finish_rabitq_dist` weighted term uses p0 + 2*p1 + 4*p2 + 8*p3; passing the full
    // weighted sum as p0 with the rest zero yields exactly `delta * weighted_pop`.
    let f_error = read_f32_at(params.f_errors_bytes, slot);
    let err_scale = if METRIC == super::METRIC_L2 { 2.0 } else { 1.0 };
    let mut lb = dist - err_scale * f_error * params.g_error;
    if METRIC != super::METRIC_DOT {
        lb = lb.max(0.0);
    }
    (dist, lb)
}

/// Scalar Fastscan v4 kernel: 32-wide transposed-nibble codes accumulated per slot with
/// the shared finish/prune logic (reference for the SIMD kernels).
#[inline]
pub(super) fn score_leaf_fastscan_scalar<const METRIC: u8, const MASKED: bool>(
    params: &super::FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<super::LeafCandidate>,
) {
    let n = params.slot_cap;
    if n == 0 {
        return;
    }
    debug_assert_eq!(params.padded_dim % 4, 0);
    debug_assert_eq!(params.q_values.len(), params.padded_dim);
    let groups = params.padded_dim / 4;
    let blocks = n.div_ceil(32);
    if !MASKED {
        out.reserve(n);
    }
    for block in 0..blocks {
        let block_base = block * groups * 16;
        let block_bytes = &params.codes_bytes[block_base..block_base + groups * 16];
        for lane in 0..32usize {
            let slot = block * 32 + lane;
            if slot >= n {
                break;
            }
            if MASKED && ((allowed_slots[slot / 64] >> (slot % 64)) & 1) == 0 {
                continue;
            }
            let mut weighted: u32 = 0;
            let mut p_x: u32 = 0;
            for s in 0..groups {
                let byte = block_bytes[s * 16 + lane / 2];
                let nib = if lane & 1 == 0 { byte & 0x0F } else { byte >> 4 };
                for j in 0..4 {
                    if (nib >> j) & 1 != 0 {
                        weighted += params.q_values[s * 4 + j] as u32;
                        p_x += 1;
                    }
                }
            }
            let (dist, lb) = fastscan_slot_dist::<METRIC>(params, slot, weighted, p_x);
            if let Some(t) = params.prune_threshold
                && lb > t
            {
                continue;
            }
            let doc_id = u64::from_le_bytes(
                params.doc_ids_bytes[slot * 8..slot * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            out.push(super::LeafCandidate {
                doc_id,
                dist,
                lower_bound: lb,
            });
        }
    }
}
