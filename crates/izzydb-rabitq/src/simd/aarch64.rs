use super::scalar::score_single_entry_scalar;
use super::{
    FastscanEx1RefineParams, FastscanSlotCandidate, LeafCandidate, METRIC_COSINE, METRIC_L2,
    RabitqLeafScoreParams,
};

#[target_feature(enable = "neon")]
pub(super) unsafe fn score_leaf_neon<const METRIC: u8, const MASKED: bool>(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<LeafCandidate>,
) {
    use std::arch::aarch64::*;

    let n = params.slot_cap;
    let padded_n = n.next_multiple_of(8);
    let words = params.rabitq_words;
    if !MASKED {
        out.reserve(n);
    }

    let v_vl = vdupq_n_f32(params.vl);
    let v_delta = vdupq_n_f32(params.delta);
    let v_two = vdupq_n_f32(2.0);
    let v_neg_sum_q = vdupq_n_f32(-params.sum_q);
    let v_inv_sqrt = vdupq_n_f32(params.inv_sqrt_padded_dim);
    let v_q_res_sq = vdupq_n_f32(params.q_res_norm_sq);
    let v_half = vdupq_n_f32(0.5);
    let v_zero = vdupq_n_f32(0.0);
    let v_zero_res_dist = vdupq_n_f32(params.zero_res_dist);

    let codes_ptr = params.codes_bytes.as_ptr();
    let pop_ptr = params.code_popcounts_bytes.as_ptr();
    let res_sq_ptr = params.res_norm_sqs_bytes.as_ptr();
    let scales_ptr = params.scales_bytes.as_ptr();
    let doc_ids_ptr = params.doc_ids_bytes.as_ptr();
    let pop_u32 = params.popcount_u32;

    let loop_end = if MASKED { padded_n } else { n & !3 };
    let mut i = 0usize;
    while i < loop_end {
        let nibble_mask = if MASKED {
            let m = ((allowed_slots[i / 64] >> (i % 64)) & 0xF) as u8;
            if m == 0 {
                i += 4;
                continue;
            }
            m
        } else {
            0xF
        };

        let mut total_0 = vdupq_n_u32(0);
        let mut total_1 = vdupq_n_u32(0);
        let mut total_2 = vdupq_n_u32(0);
        let mut total_3 = vdupq_n_u32(0);

        let tile = i >> 3;
        let half_off = (i & 4) * 8; // 0 for lanes 0..4, 32 for lanes 4..8
        let tile_byte_base = tile * words * 64 + half_off;

        let mut w_start = 0usize;
        while w_start < words {
            let w_end = (w_start + 1024).min(words);
            let mut acc_0_lo = vdupq_n_u16(0);
            let mut acc_1_lo = vdupq_n_u16(0);
            let mut acc_2_lo = vdupq_n_u16(0);
            let mut acc_3_lo = vdupq_n_u16(0);

            let mut acc_0_hi = vdupq_n_u16(0);
            let mut acc_1_hi = vdupq_n_u16(0);
            let mut acc_2_hi = vdupq_n_u16(0);
            let mut acc_3_hi = vdupq_n_u16(0);

            for w in w_start..w_end {
                unsafe {
                    let base = tile_byte_base + w * 64;
                    let x_lo = vld1q_u8(codes_ptr.add(base));
                    let x_hi = vld1q_u8(codes_ptr.add(base + 16));

                    let q0w = vreinterpretq_u8_u64(vdupq_n_u64(*params.q0.get_unchecked(w)));
                    let q1w = vreinterpretq_u8_u64(vdupq_n_u64(*params.q1.get_unchecked(w)));
                    let q2w = vreinterpretq_u8_u64(vdupq_n_u64(*params.q2.get_unchecked(w)));
                    let q3w = vreinterpretq_u8_u64(vdupq_n_u64(*params.q3.get_unchecked(w)));

                    acc_0_lo = vpadalq_u8(acc_0_lo, vcntq_u8(vandq_u8(x_lo, q0w)));
                    acc_1_lo = vpadalq_u8(acc_1_lo, vcntq_u8(vandq_u8(x_lo, q1w)));
                    acc_2_lo = vpadalq_u8(acc_2_lo, vcntq_u8(vandq_u8(x_lo, q2w)));
                    acc_3_lo = vpadalq_u8(acc_3_lo, vcntq_u8(vandq_u8(x_lo, q3w)));

                    acc_0_hi = vpadalq_u8(acc_0_hi, vcntq_u8(vandq_u8(x_hi, q0w)));
                    acc_1_hi = vpadalq_u8(acc_1_hi, vcntq_u8(vandq_u8(x_hi, q1w)));
                    acc_2_hi = vpadalq_u8(acc_2_hi, vcntq_u8(vandq_u8(x_hi, q2w)));
                    acc_3_hi = vpadalq_u8(acc_3_hi, vcntq_u8(vandq_u8(x_hi, q3w)));
                }
            }

            total_0 = vaddq_u32(total_0, vpaddlq_u16(vpaddq_u16(acc_0_lo, acc_0_hi)));
            total_1 = vaddq_u32(total_1, vpaddlq_u16(vpaddq_u16(acc_1_lo, acc_1_hi)));
            total_2 = vaddq_u32(total_2, vpaddlq_u16(vpaddq_u16(acc_2_lo, acc_2_hi)));
            total_3 = vaddq_u32(total_3, vpaddlq_u16(vpaddq_u16(acc_3_lo, acc_3_hi)));
            w_start = w_end;
        }

        let w1 = vshlq_n_u32::<1>(total_1);
        let w2 = vshlq_n_u32::<2>(total_2);
        let w3 = vshlq_n_u32::<3>(total_3);
        let weighted_u32 = vaddq_u32(vaddq_u32(total_0, w1), vaddq_u32(w2, w3));

        let total_x = unsafe {
            if pop_u32 {
                vreinterpretq_u32_u8(vld1q_u8(pop_ptr.add(i * 4)))
            } else {
                vmovl_u16(vreinterpret_u16_u8(vld1_u8(pop_ptr.add(i * 2))))
            }
        };
        let px_f = vcvtq_f32_u32(total_x);
        let wp_f = vcvtq_f32_u32(weighted_u32);

        let sum_x_q = vfmaq_f32(vmulq_f32(v_vl, px_f), v_delta, wp_f);
        let o_bar_dot_q = vmulq_f32(vfmaq_f32(v_neg_sum_q, v_two, sum_x_q), v_inv_sqrt);

        let v_scale = unsafe { vreinterpretq_f32_u8(vld1q_u8(scales_ptr.add(i * 4))) };
        let v_res_sq = unsafe { vreinterpretq_f32_u8(vld1q_u8(res_sq_ptr.add(i * 4))) };
        let est_r_dot_q = vmulq_f32(v_scale, o_bar_dot_q);

        let raw_dist = match METRIC {
            METRIC_L2 => {
                let d = vfmsq_f32(vaddq_f32(v_res_sq, v_q_res_sq), v_two, est_r_dot_q);
                vmaxq_f32(v_zero, d)
            }
            METRIC_COSINE => {
                let d = vfmsq_f32(vaddq_f32(v_res_sq, v_q_res_sq), v_two, est_r_dot_q);
                vmaxq_f32(v_zero, vmulq_f32(v_half, d))
            }
            _ => vsubq_f32(v_zero_res_dist, est_r_dot_q),
        };

        let zero_mask = vceqq_f32(v_res_sq, v_zero);
        let final_dist = vbslq_f32(zero_mask, v_zero_res_dist, raw_dist);

        let mut dists = [0.0f32; 4];
        let mut doc_ids = [0u64; 4];
        unsafe {
            vst1q_f32(dists.as_mut_ptr(), final_dist);
            std::ptr::copy_nonoverlapping(doc_ids_ptr.add(i * 8), doc_ids.as_mut_ptr() as *mut u8, 32);
        }

        if !MASKED || nibble_mask == 0xF {
            for lane in 0..4 {
                out.push(LeafCandidate {
                    doc_id: doc_ids[lane],
                    dist: dists[lane],
                    lower_bound: dists[lane],
                });
            }
        } else {
            for lane in 0..4 {
                if (nibble_mask >> lane) & 1 != 0 && i + lane < n {
                    out.push(LeafCandidate {
                        doc_id: doc_ids[lane],
                        dist: dists[lane],
                        lower_bound: dists[lane],
                    });
                }
            }
        }

        i += 4;
    }

    if !MASKED {
        while i < n {
            out.push(score_single_entry_scalar::<METRIC>(params, i));
            i += 1;
        }
    }
}

/// Build per-subquantizer Fastscan LUTs (see the x86 kernel for the layout).
fn fastscan_luts(params: &super::FastscanLeafScoreParams<'_>) -> Vec<u8> {
    let groups = params.padded_dim / 4;
    let mut lut = vec![0u8; groups * 16];
    for s in 0..groups {
        // DP recurrence: lut[n] = lut[n without lowest set bit] + q[4s + tz(n)].
        lut[s * 16] = 0;
        for nib in 1..16usize {
            let j = nib.trailing_zeros() as usize;
            lut[s * 16 + nib] = lut[s * 16 + (nib ^ (1 << j))] + params.q_values[s * 4 + j];
        }
    }
    lut
}

/// Scalar-refined NEON candidate summation for 2-bit extended RaBitQ.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn refine_ex1_neon<const METRIC: u8>(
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
    use std::arch::aarch64::*;
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut xor_pop = 0u32;
    let ptr = rot_q_diff.as_ptr();
    for w in 0..c1_words.len() {
        let a = c1_words[w];
        let b = cex_words[w];
        xor_pop += (a ^ b).count_ones();
        for c in 0..16usize {
            let off = w * 64 + c * 4;
            let v = unsafe { vld1q_f32(ptr.add(off)) };
            let bits1 = ((a >> (c * 4)) & 0xF) as u32;
            let bits2 = ((b >> (c * 4)) & 0xF) as u32;
            let man1 = [
                if bits1 & 1 != 0 { u32::MAX } else { 0 },
                if bits1 & 2 != 0 { u32::MAX } else { 0 },
                if bits1 & 4 != 0 { u32::MAX } else { 0 },
                if bits1 & 8 != 0 { u32::MAX } else { 0 },
            ];
            let man2 = [
                if bits2 & 1 != 0 { u32::MAX } else { 0 },
                if bits2 & 2 != 0 { u32::MAX } else { 0 },
                if bits2 & 4 != 0 { u32::MAX } else { 0 },
                if bits2 & 8 != 0 { u32::MAX } else { 0 },
            ];
            let m1 = unsafe { vld1q_u32(man1.as_ptr()) };
            let m2 = unsafe { vld1q_u32(man2.as_ptr()) };
            let masked1 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), m1));
            let masked2 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), m2));
            acc1 = vaddq_f32(acc1, masked1);
            acc2 = vaddq_f32(acc2, masked2);
        }
    }
    let sum_c1 = vaddvq_f32(acc1);
    let sum_cex = vaddvq_f32(acc2);
    let padded_dim = rot_q_diff.len();
    let xbar_norm_sq = (9 * padded_dim as u32).saturating_sub(8 * xor_pop);
    super::scalar::finish_ex1_dist::<METRIC>(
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

/// Batched NEON 2-bit refinement over Fastscan v5 survivors.
#[target_feature(enable = "neon")]
pub(super) unsafe fn refine_ex1_fastscan_slots_neon<const METRIC: u8>(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    let words = params.rabitq_words;
    let padded_dim = params.padded_dim;
    let mut bufs = super::scalar::FastscanEx1WordBufs::new(words);
    let mut refined = 0usize;

    for hit in slot_hits {
        let slot = hit.slot as usize;
        let res_norm_sq = super::scalar::read_factor_at(
            params.res_norm_sqs_bytes,
            params.factors_f16,
            slot,
        );
        let (dist, lb) = if res_norm_sq <= 0.0 {
            (params.zero_res_dist, params.zero_res_dist)
        } else {
            let ex_scale = super::scalar::read_factor_at(
                params.ex_scales_bytes,
                params.factors_f16,
                slot,
            );
            if ex_scale <= 0.0 {
                (hit.dist, hit.lower_bound)
            } else {
                refined += 1;
                let (c1_buf, ex_buf) = bufs.words_mut();
                super::scalar::extract_fastscan_c1_words(
                    params.codes_bytes,
                    padded_dim,
                    slot,
                    c1_buf,
                );
                super::scalar::extract_fastscan_ex_words(
                    params.ex_codes_bytes,
                    words,
                    slot,
                    ex_buf,
                );
                unsafe {
                    refine_ex1_neon::<METRIC>(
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
            }
        };
        if let Some(threshold) = params.prune_threshold
            && lb > threshold
        {
            continue;
        }
        out.push(LeafCandidate {
            doc_id: params.row_ids.get(slot),
            dist,
            lower_bound: lb,
        });
    }
    if let Some(count) = ex1_refined_count {
        *count += refined;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn score_leaf_fastscan_neon<
    const METRIC: u8,
    const MASKED: bool,
    F: FnMut(u32, f32, f32),
>(
    params: &super::FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    emit: &mut F,
) {
    use std::arch::aarch64::*;
    use super::scalar::fastscan_slot_dist;

    let n = params.slot_cap;
    let groups = params.padded_dim / 4;
    let blocks = n.div_ceil(32);
    let lut = fastscan_luts(params);
    let codes_ptr = params.codes_bytes.as_ptr();
    let lut_ptr = lut.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let pop_lut = vld1q_u8(super::NIBBLE_POPCOUNT_LUT.as_ptr());

    for block in 0..blocks {
        unsafe {
            let mut qe_lo = vdupq_n_u16(0);
            let mut qe_hi = vdupq_n_u16(0);
            let mut qo_lo = vdupq_n_u16(0);
            let mut qo_hi = vdupq_n_u16(0);
            let mut pe_lo = vdupq_n_u16(0);
            let mut pe_hi = vdupq_n_u16(0);
            let mut po_lo = vdupq_n_u16(0);
            let mut po_hi = vdupq_n_u16(0);
            let block_ptr = codes_ptr.add(block * groups * 16);
            for s in 0..groups {
                let packed = vld1q_u8(block_ptr.add(s * 16));
                let lutv = vld1q_u8(lut_ptr.add(s * 16));
                let even_idx = vandq_u8(packed, mask0f);
                let odd_idx = vandq_u8(vshrq_n_u8::<4>(packed), mask0f);
                let even_q = vqtbl1q_u8(lutv, even_idx);
                let odd_q = vqtbl1q_u8(lutv, odd_idx);
                let even_px = vqtbl1q_u8(pop_lut, even_idx);
                let odd_px = vqtbl1q_u8(pop_lut, odd_idx);
                qe_lo = vaddq_u16(qe_lo, vmovl_u8(vget_low_u8(even_q)));
                qe_hi = vaddq_u16(qe_hi, vmovl_u8(vget_high_u8(even_q)));
                qo_lo = vaddq_u16(qo_lo, vmovl_u8(vget_low_u8(odd_q)));
                qo_hi = vaddq_u16(qo_hi, vmovl_u8(vget_high_u8(odd_q)));
                pe_lo = vaddq_u16(pe_lo, vmovl_u8(vget_low_u8(even_px)));
                pe_hi = vaddq_u16(pe_hi, vmovl_u8(vget_high_u8(even_px)));
                po_lo = vaddq_u16(po_lo, vmovl_u8(vget_low_u8(odd_px)));
                po_hi = vaddq_u16(po_hi, vmovl_u8(vget_high_u8(odd_px)));
            }
            let mut ew = [0u16; 16];
            let mut ow = [0u16; 16];
            let mut pxe = [0u16; 16];
            let mut pxo = [0u16; 16];
            vst1q_u16(ew.as_mut_ptr(), qe_lo);
            vst1q_u16(ew.as_mut_ptr().add(8), qe_hi);
            vst1q_u16(ow.as_mut_ptr(), qo_lo);
            vst1q_u16(ow.as_mut_ptr().add(8), qo_hi);
            vst1q_u16(pxe.as_mut_ptr(), pe_lo);
            vst1q_u16(pxe.as_mut_ptr().add(8), pe_hi);
            vst1q_u16(pxo.as_mut_ptr(), po_lo);
            vst1q_u16(pxo.as_mut_ptr().add(8), po_hi);

            for lane in 0..32usize {
                let slot = block * 32 + lane;
                if slot >= n {
                    break;
                }
                if MASKED && ((allowed_slots[slot / 64] >> (slot % 64)) & 1) == 0 {
                    continue;
                }
                let (weighted, pops) = if lane & 1 == 0 {
                    (ew[lane / 2] as u32, pxe[lane / 2] as u32)
                } else {
                    (ow[lane / 2] as u32, pxo[lane / 2] as u32)
                };
                let (dist, lb) = fastscan_slot_dist::<METRIC>(params, slot, weighted, pops);
                if let Some(t) = params.prune_threshold
                    && lb > t
                {
                    continue;
                }
                emit(slot as u32, dist, lb);
            }
        }
    }
}
