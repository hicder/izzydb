use izzydb_core::simd::f16_bits_to_f32;

use crate::quantizer::ex1_error_factor;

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

/// Read one stored leaf factor (`f32` when `factors_f16` is false, else IEEE binary16)
/// at `slot` from a little-endian padded byte slice.
#[inline(always)]
pub(super) fn read_factor_at(bytes: &[u8], factors_f16: bool, slot: usize) -> f32 {
    if factors_f16 {
        let off = slot * 2;
        f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
    } else {
        let off = slot * 4;
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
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

/// Finish one Fastscan slot estimate from its integer accumulators: returns
/// `(dist, lower_bound)` using the same estimator algebra as the popcount kernels
/// plus the stored-`f_error` lower bound (`dist - err_scale * f_error * g_error`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn fastscan_slot_dist<const METRIC: u8>(
    params: &super::FastscanLeafScoreParams<'_>,
    slot: usize,
    weighted_pop: u32,
    p_x: u32,
) -> (f32, f32) {
    let res_norm_sq = read_factor_at(params.res_norm_sqs_bytes, params.factors_f16, slot);
    if res_norm_sq == 0.0 {
        return (params.zero_res_dist, params.zero_res_dist);
    }
    let scale = read_factor_at(params.scales_bytes, params.factors_f16, slot);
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
    let f_error = read_factor_at(params.f_errors_bytes, params.factors_f16, slot);
    let err_scale = if METRIC == super::METRIC_L2 { 2.0 } else { 1.0 };
    let mut lb = dist - err_scale * f_error * params.g_error;
    if METRIC != super::METRIC_DOT {
        lb = lb.max(0.0);
    }
    (dist, lb)
}

/// Scalar Fastscan v5 kernel: 32-wide transposed-nibble codes accumulated per slot with
/// on-the-fly nibble-popcount `p_x` and `f16`/`f32` factor widening.
#[inline]
pub(super) fn score_leaf_fastscan_scalar<
    const METRIC: u8,
    const MASKED: bool,
    F: FnMut(u32, f32, f32),
>(
    params: &super::FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    emit: &mut F,
) {
    let n = params.slot_cap;
    if n == 0 {
        return;
    }
    debug_assert_eq!(params.padded_dim % 4, 0);
    debug_assert_eq!(params.q_values.len(), params.padded_dim);
    let groups = params.padded_dim / 4;
    let blocks = n.div_ceil(32);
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
                p_x += nib.count_ones();
                for j in 0..4 {
                    if (nib >> j) & 1 != 0 {
                        weighted += params.q_values[s * 4 + j] as u32;
                    }
                }
            }
            let (dist, lb) = fastscan_slot_dist::<METRIC>(params, slot, weighted, p_x);
            if let Some(t) = params.prune_threshold
                && lb > t
            {
                continue;
            }
            emit(slot as u32, dist, lb);
        }
    }
}

/// Finish a refined 2-bit estimate from the summed query projections and exact
/// `xbar_norm_sq`, returning `(dist, lower_bound)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn finish_ex1_dist<const METRIC: u8>(
    sum_c1: f32,
    sum_cex: f32,
    sum_rot_q: f32,
    res_norm_sq: f32,
    ex_scale: f32,
    xbar_norm_sq: u32,
    padded_dim: usize,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    g_error: f32,
) -> (f32, f32) {
    if res_norm_sq <= 0.0 {
        return (zero_res_dist, zero_res_dist);
    }
    let est_r_dot_q = ex_scale * (4.0 * sum_c1 + 2.0 * sum_cex - 3.0 * sum_rot_q);
    let dist = match METRIC {
        super::METRIC_L2 => (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0),
        super::METRIC_COSINE => {
            (0.5 * (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0)
        }
        _ => zero_res_dist - est_r_dot_q,
    };
    let f_error = ex1_error_factor(res_norm_sq, ex_scale, xbar_norm_sq, padded_dim);
    let err_scale = if METRIC == super::METRIC_L2 { 2.0 } else { 1.0 };
    let mut lb = dist - err_scale * f_error * g_error;
    if METRIC != super::METRIC_DOT {
        lb = lb.max(0.0);
    }
    (dist, lb)
}

/// Reusable word buffers for refining one Fastscan survivor slot in portable/fallback paths.
///
/// Keeps up to 64 code words per array on the stack (`padded_dim <= 4096`) and falls back to
/// heap storage only for larger padded dimensions.
///
/// ```text
/// let mut bufs = FastscanEx1WordBufs::new(2);
/// let (c1_words, ex_words) = bufs.words_mut();
/// ```
pub(super) struct FastscanEx1WordBufs {
    /// Stack storage for 1-bit code words (up to 64 words).
    stack_c1: [u64; 64],
    /// Stack storage for 2-bit extension code words (up to 64 words).
    stack_ex: [u64; 64],
    /// Heap fallback for 1-bit code words when `words > 64`.
    heap_c1: Vec<u64>,
    /// Heap fallback for 2-bit extension code words when `words > 64`.
    heap_ex: Vec<u64>,
    /// Number of code words per slot.
    words: usize,
}

impl FastscanEx1WordBufs {
    /// Allocate fallback storage only when `words` exceeds the 64-word stack capacity.
    #[inline]
    pub(super) fn new(words: usize) -> Self {
        let use_heap = words > 64;
        Self {
            stack_c1: [0u64; 64],
            stack_ex: [0u64; 64],
            heap_c1: if use_heap { vec![0u64; words] } else { Vec::new() },
            heap_ex: if use_heap { vec![0u64; words] } else { Vec::new() },
            words,
        }
    }

    /// Borrow the 1-bit and 2-bit word buffers of length `words`.
    #[inline]
    pub(super) fn words_mut(&mut self) -> (&mut [u64], &mut [u64]) {
        if self.words <= 64 {
            (
                &mut self.stack_c1[..self.words],
                &mut self.stack_ex[..self.words],
            )
        } else {
            (&mut self.heap_c1[..], &mut self.heap_ex[..])
        }
    }
}

/// Extract the transposed 1-bit `c_1` code words of `slot` from serialized Fastscan v5
/// `codes_bytes` into `out`, overwriting every word.
#[inline]
pub(super) fn extract_fastscan_c1_words(
    codes_bytes: &[u8],
    padded_dim: usize,
    slot: usize,
    out: &mut [u64],
) {
    let words = padded_dim / 64;
    debug_assert_eq!(out.len(), words);
    let groups = padded_dim / 4;
    let block = slot / 32;
    let lane = slot % 32;
    let byte_in_block = (lane / 2) & 15;
    let shift = ((lane & 1) * 4) as u32;
    let base = block * groups * 16;
    let block_bytes = &codes_bytes[base..base + groups * 16];
    for (w, dst) in out.iter_mut().enumerate() {
        let word_base = w * 256;
        let mut word = 0u64;
        for g in 0..16 {
            let byte = block_bytes[word_base + g * 16 + byte_in_block];
            let nib = ((byte >> shift) & 0x0F) as u64;
            word |= nib << (g * 4);
        }
        *dst = word;
    }
}

/// Extract the slot-major inline 2-bit `c_ex` code words of `slot` into `out`, overwriting
/// every word.
#[inline]
pub(super) fn extract_fastscan_ex_words(
    ex_codes_bytes: &[u8],
    rabitq_words: usize,
    slot: usize,
    out: &mut [u64],
) {
    debug_assert_eq!(out.len(), rabitq_words);
    let base = slot * rabitq_words * 8;
    let src = &ex_codes_bytes[base..base + rabitq_words * 8];
    for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(*chunk);
    }
}

/// Portable batch refinement of Fastscan survivors using inline 2-bit extended RaBitQ codes.
///
/// Applies the same per-slot semantics as the one-candidate helper loop: zero residual norms
/// return `zero_res_dist`, zero extension scales keep the 1-bit `(dist, lower_bound)`, and
/// positive candidates are refined in scalar arithmetic before optional lower-bound pruning.
pub(super) fn refine_ex1_fastscan_slots_scalar<const METRIC: u8>(
    params: &super::FastscanEx1RefineParams<'_>,
    slot_hits: &[super::FastscanSlotCandidate],
    out: &mut Vec<super::LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    let words = params.rabitq_words;
    let padded_dim = params.padded_dim;
    let mut bufs = FastscanEx1WordBufs::new(words);
    let mut refined = 0usize;
    for hit in slot_hits {
        let slot = hit.slot as usize;
        let res_norm_sq = read_factor_at(params.res_norm_sqs_bytes, params.factors_f16, slot);
        let (dist, lb) = if res_norm_sq <= 0.0 {
            (params.zero_res_dist, params.zero_res_dist)
        } else {
            let ex_scale = read_factor_at(params.ex_scales_bytes, params.factors_f16, slot);
            if ex_scale <= 0.0 {
                (hit.dist, hit.lower_bound)
            } else {
                refined += 1;
                let (c1_buf, ex_buf) = bufs.words_mut();
                extract_fastscan_c1_words(params.codes_bytes, padded_dim, slot, c1_buf);
                extract_fastscan_ex_words(params.ex_codes_bytes, words, slot, ex_buf);
                refine_ex1_scalar::<METRIC>(
                    c1_buf,
                    ex_buf,
                    params.rot_q_diff,
                    params.sum_rot_q,
                    res_norm_sq,
                    ex_scale,
                    params.q_res_norm_sq,
                    params.zero_res_dist,
                    params.g_error,
                )
            }
        };
        if let Some(threshold) = params.prune_threshold
            && lb > threshold
        {
            continue;
        }
        out.push(super::LeafCandidate {
            doc_id: params.row_ids.get(slot),
            dist,
            lower_bound: lb,
        });
    }
    if let Some(count) = ex1_refined_count {
        *count += refined;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn refine_ex1_scalar<const METRIC: u8>(
    c1_words: &[u64],
    cex_words: &[u64],
    rot_q_diff: &[f32],
    sum_rot_q: f32,
    res_norm_sq: f32,
    ex_scale: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    g_error: f32,
) -> (f32, f32) {
    let mut sum_c1 = 0.0f32;
    let mut sum_cex = 0.0f32;
    let mut xor_pop = 0u32;
    for (w, (&a, &b)) in c1_words.iter().zip(cex_words.iter()).enumerate() {
        xor_pop += (a ^ b).count_ones();
        let base = w * 64;
        let mut bits = a;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            sum_c1 += rot_q_diff[base + bit];
        }
        let mut bits = b;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            sum_cex += rot_q_diff[base + bit];
        }
    }
    let padded_dim = rot_q_diff.len();
    let xbar_norm_sq = (9 * padded_dim as u32).saturating_sub(8 * xor_pop);
    finish_ex1_dist::<METRIC>(
        sum_c1,
        sum_cex,
        sum_rot_q,
        res_norm_sq,
        ex_scale,
        xbar_norm_sq,
        padded_dim,
        q_res_norm_sq,
        zero_res_dist,
        g_error,
    )
}
