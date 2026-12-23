use crate::quantizer::QuantizedQueryMeta;
use super::scalar::{score_leaf_scalar, score_single_entry_scalar};
use super::{
    FastscanEx1RefineParams, FastscanSlotCandidate, LeafCandidate, METRIC_COSINE, METRIC_L2,
    RabitqLeafScoreParams,
};

#[target_feature(enable = "popcnt")]
pub(super) unsafe fn score_leaf_popcnt<const METRIC: u8, const MASKED: bool>(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<LeafCandidate>,
) {
    score_leaf_scalar::<METRIC, MASKED>(params, allowed_slots, out);
}

#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,fma")]
pub(super) unsafe fn score_leaf_avx512<const METRIC: u8, const MASKED: bool>(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<LeafCandidate>,
) {
    use std::arch::x86_64::*;

    let n = params.slot_cap;
    let padded_n = n.next_multiple_of(8);
    let words = params.rabitq_words;
    if !MASKED {
        out.reserve(n);
    }

    let v_vl = _mm256_set1_ps(params.vl);
    let v_delta = _mm256_set1_ps(params.delta);
    let v_two = _mm256_set1_ps(2.0);
    let v_sum_q = _mm256_set1_ps(params.sum_q);
    let v_inv_sqrt = _mm256_set1_ps(params.inv_sqrt_padded_dim);
    let v_q_res_sq = _mm256_set1_ps(params.q_res_norm_sq);
    let v_half = _mm256_set1_ps(0.5);
    let v_zero = _mm256_setzero_ps();
    let v_zero_res_dist = _mm256_set1_ps(params.zero_res_dist);

    let codes_ptr = params.codes_bytes.as_ptr();
    let pop_ptr = params.code_popcounts_bytes.as_ptr();
    let res_sq_ptr = params.res_norm_sqs_bytes.as_ptr() as *const f32;
    let scales_ptr = params.scales_bytes.as_ptr() as *const f32;
    let doc_ids_ptr = params.doc_ids_bytes.as_ptr();
    let pop_u32 = params.popcount_u32;

    let loop_end = if MASKED { padded_n } else { n & !7 };
    let mut i = 0usize;
    let mut tile = 0usize;
    while i < loop_end {
        let byte_mask = if MASKED {
            let m = ((allowed_slots[i / 64] >> (i % 64)) & 0xFF) as u8;
            if m == 0 {
                i += 8;
                tile += 1;
                continue;
            }
            m
        } else {
            0xFF
        };

        let mut acc_0 = _mm512_setzero_si512();
        let mut acc_1 = _mm512_setzero_si512();
        let mut acc_2 = _mm512_setzero_si512();
        let mut acc_3 = _mm512_setzero_si512();

        let tile_byte_base = tile * words * 64;
        for w in 0..words {
            unsafe {
                let x = _mm512_loadu_si512(codes_ptr.add(tile_byte_base + w * 64) as *const __m512i);
                let q0w = _mm512_set1_epi64(*params.q0.get_unchecked(w) as i64);
                let q1w = _mm512_set1_epi64(*params.q1.get_unchecked(w) as i64);
                let q2w = _mm512_set1_epi64(*params.q2.get_unchecked(w) as i64);
                let q3w = _mm512_set1_epi64(*params.q3.get_unchecked(w) as i64);

                acc_0 = _mm512_add_epi64(acc_0, _mm512_popcnt_epi64(_mm512_and_si512(x, q0w)));
                acc_1 = _mm512_add_epi64(acc_1, _mm512_popcnt_epi64(_mm512_and_si512(x, q1w)));
                acc_2 = _mm512_add_epi64(acc_2, _mm512_popcnt_epi64(_mm512_and_si512(x, q2w)));
                acc_3 = _mm512_add_epi64(acc_3, _mm512_popcnt_epi64(_mm512_and_si512(x, q3w)));
            }
        }

        let w1 = _mm512_slli_epi64(acc_1, 1);
        let w2 = _mm512_slli_epi64(acc_2, 2);
        let w3 = _mm512_slli_epi64(acc_3, 3);
        let weighted_i64 = _mm512_add_epi64(_mm512_add_epi64(acc_0, w1), _mm512_add_epi64(w2, w3));

        let px_i32 = unsafe {
            if pop_u32 {
                _mm256_loadu_si256(pop_ptr.add(i * 4) as *const __m256i)
            } else {
                _mm256_cvtepu16_epi32(_mm_loadu_si128(pop_ptr.add(i * 2) as *const __m128i))
            }
        };
        let px_f = _mm256_cvtepi32_ps(px_i32);
        let wp_f = _mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(weighted_i64));

        let sum_x_q = _mm256_fmadd_ps(v_delta, wp_f, _mm256_mul_ps(v_vl, px_f));
        let o_bar_dot_q = _mm256_mul_ps(_mm256_fmsub_ps(v_two, sum_x_q, v_sum_q), v_inv_sqrt);

        let v_scale = unsafe { _mm256_loadu_ps(scales_ptr.add(i)) };
        let v_res_sq = unsafe { _mm256_loadu_ps(res_sq_ptr.add(i)) };
        let est_r_dot_q = _mm256_mul_ps(v_scale, o_bar_dot_q);

        let raw_dist = match METRIC {
            METRIC_L2 => {
                let d = _mm256_fnmadd_ps(v_two, est_r_dot_q, _mm256_add_ps(v_res_sq, v_q_res_sq));
                _mm256_max_ps(v_zero, d)
            }
            METRIC_COSINE => {
                let d = _mm256_fnmadd_ps(v_two, est_r_dot_q, _mm256_add_ps(v_res_sq, v_q_res_sq));
                _mm256_max_ps(v_zero, _mm256_mul_ps(v_half, d))
            }
            _ => _mm256_sub_ps(v_zero_res_dist, est_r_dot_q),
        };

        let zero_mask = _mm256_cmp_ps(v_res_sq, v_zero, _CMP_EQ_OQ);
        let final_dist = _mm256_blendv_ps(raw_dist, v_zero_res_dist, zero_mask);

        let mut dists = [0.0f32; 8];
        let mut doc_ids = [0u64; 8];
        unsafe {
            _mm256_storeu_ps(dists.as_mut_ptr(), final_dist);
            std::ptr::copy_nonoverlapping(doc_ids_ptr.add(i * 8), doc_ids.as_mut_ptr() as *mut u8, 64);
        }

        if !MASKED || byte_mask == 0xFF {
            for lane in 0..8 {
                out.push(LeafCandidate {
                    doc_id: doc_ids[lane],
                    dist: dists[lane],
                    lower_bound: dists[lane],
                });
            }
        } else {
            let mut m = byte_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if i + lane < n {
                    out.push(LeafCandidate {
                        doc_id: doc_ids[lane],
                        dist: dists[lane],
                        lower_bound: dists[lane],
                    });
                }
            }
        }

        i += 8;
        tile += 1;
    }

    if !MASKED {
        while i < n {
            out.push(score_single_entry_scalar::<METRIC>(params, i));
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn score_4bit_batch_avx512vnni<const METRIC: u8>(
    slab: &[u8],
    locals: &[u32],
    stride: usize,
    q_even: &[i8],
    q_odd: &[i8],
    delta_q: f32,
    sum_rot_q: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    out_dists: &mut [f32],
) {
    use std::arch::x86_64::*;

    let nibble_len = q_even.len();
    let mask_0f = _mm512_set1_epi8(0x0F);
    let q_even_ptr = q_even.as_ptr();
    let q_odd_ptr = q_odd.as_ptr();
    let slab_ptr = slab.as_ptr();
    let slab_len = slab.len();
    let n = locals.len();

    for i in 0..n {
        if i + 16 < n {
            let p_off = (locals[i + 16] as usize) * stride;
            if p_off + stride <= slab_len {
                unsafe {
                    let p = slab_ptr.add(p_off) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    if stride > 64 {
                        _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    }
                }
            }
        }
        let off = (locals[i] as usize) * stride;
        let slot = &slab[off..off + stride];
        let res_norm_sq = f32::from_le_bytes(slot[0..4].try_into().unwrap());
        if res_norm_sq.is_nan() {
            out_dists[i] = f32::NAN;
            continue;
        }
        if (res_norm_sq == 0.0 && METRIC != super::METRIC_DOT) || f32::from_le_bytes(slot[8..12].try_into().unwrap()) == 0.0 {
            out_dists[i] = zero_res_dist;
            continue;
        }
        let vl = f32::from_le_bytes(slot[4..8].try_into().unwrap());
        let delta_v = f32::from_le_bytes(slot[8..12].try_into().unwrap());
        let nib_ptr = slot[12..].as_ptr();

        let mut acc = _mm512_setzero_si512();
        let mut pos = 0usize;
        while pos + 64 <= nibble_len {
            let packed = unsafe { _mm512_loadu_si512(nib_ptr.add(pos) as *const _) };
            let lo = _mm512_and_si512(packed, mask_0f);
            let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(packed), mask_0f);
            let qe = unsafe { _mm512_loadu_si512(q_even_ptr.add(pos) as *const _) };
            let qo = unsafe { _mm512_loadu_si512(q_odd_ptr.add(pos) as *const _) };
            acc = _mm512_dpbusd_epi32(acc, lo, qe);
            acc = _mm512_dpbusd_epi32(acc, hi, qo);
            pos += 64;
        }
        let mut ip_i32 = _mm512_reduce_add_epi32(acc);
        while pos < nibble_len {
            let b = unsafe { *nib_ptr.add(pos) };
            let qe = unsafe { *q_even_ptr.add(pos) } as i32;
            let qo = unsafe { *q_odd_ptr.add(pos) } as i32;
            ip_i32 += ((b & 0x0F) as i32) * qe + (((b >> 4) & 0x0F) as i32) * qo;
            pos += 1;
        }
        let est_r_dot_q = vl * sum_rot_q + (delta_v * delta_q) * (ip_i32 as f32);
        out_dists[i] = match METRIC {
            super::METRIC_L2 => (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0),
            super::METRIC_COSINE => {
                (0.5 * (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0)
            }
            _ => zero_res_dist - est_r_dot_q,
        };
    }
}

/// Pack `64` floats (`4` × `__m512`) quantized by `(v_min, inv_delta)` into 4 `u64` bit-planes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn pack_word64_planes_avx512(
    d0: std::arch::x86_64::__m512,
    d1: std::arch::x86_64::__m512,
    d2: std::arch::x86_64::__m512,
    d3: std::arch::x86_64::__m512,
    v_min_vec: std::arch::x86_64::__m512,
    inv_delta_vec: std::arch::x86_64::__m512,
) -> (u64, u64, u64, u64) {
    use std::arch::x86_64::*;
    let half_down = _mm512_set1_ps(0.5f32.next_down());
    let zero_i = _mm512_setzero_si512();
    let fifteen_i = _mm512_set1_epi32(15);
    let bit0 = _mm512_set1_epi32(1);
    let bit1 = _mm512_set1_epi32(2);
    let bit2 = _mm512_set1_epi32(4);
    let bit3 = _mm512_set1_epi32(8);
    let quant = |v: __m512| -> __m512i {
        let scaled = _mm512_mul_ps(_mm512_sub_ps(v, v_min_vec), inv_delta_vec);
        let rounded = _mm512_cvttps_epi32(_mm512_add_ps(scaled, half_down));
        _mm512_min_epi32(_mm512_max_epi32(rounded, zero_i), fifteen_i)
    };
    let q0 = quant(d0);
    let q1 = quant(d1);
    let q2 = quant(d2);
    let q3 = quant(d3);

    let extract_plane = |bit_mask: __m512i| -> u64 {
        let m0 = _mm512_test_epi32_mask(q0, bit_mask) as u64;
        let m1 = _mm512_test_epi32_mask(q1, bit_mask) as u64;
        let m2 = _mm512_test_epi32_mask(q2, bit_mask) as u64;
        let m3 = _mm512_test_epi32_mask(q3, bit_mask) as u64;
        m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
    };

    (
        extract_plane(bit0),
        extract_plane(bit1),
        extract_plane(bit2),
        extract_plane(bit3),
    )
}

#[target_feature(enable = "avx512f,avx512dq")]
pub(super) unsafe fn pack_query_bits_avx512(
    rot_q: &[f32],
    planes: &mut [Vec<u64>; 4],
) -> QuantizedQueryMeta {
    use std::arch::x86_64::*;

    let num_words = rot_q.len() / 64;
    let ptr = rot_q.as_ptr();
    let mut v_min_vec = _mm512_set1_ps(f32::INFINITY);
    let mut v_max_vec = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut sum_lo = _mm512_setzero_pd();
    let mut sum_hi = _mm512_setzero_pd();

    for w in 0..num_words {
        let base = w * 64;
        for chunk in 0..4 {
            let v = unsafe { _mm512_loadu_ps(ptr.add(base + chunk * 16)) };
            v_min_vec = _mm512_min_ps(v_min_vec, v);
            v_max_vec = _mm512_max_ps(v_max_vec, v);
            sum_lo = _mm512_add_pd(sum_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
            sum_hi = _mm512_add_pd(sum_hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v)));
        }
    }

    let v_min = _mm512_reduce_min_ps(v_min_vec);
    let v_max = _mm512_reduce_max_ps(v_max_vec);
    let sum_q = (_mm512_reduce_add_pd(_mm512_add_pd(sum_lo, sum_hi))) as f32;
    let span = v_max - v_min;

    if span <= 1e-12 {
        for plane in planes.iter_mut() {
            plane.resize(num_words, 0);
            plane.fill(0);
        }
        return QuantizedQueryMeta {
            vl: v_min,
            delta: 0.0,
            sum_q,
        };
    }

    let delta = span / 15.0;
    let inv_delta = 15.0 / span;
    for plane in planes.iter_mut() {
        plane.resize(num_words, 0);
    }

    let v_min_b = _mm512_set1_ps(v_min);
    let inv_delta_b = _mm512_set1_ps(inv_delta);

    #[allow(clippy::needless_range_loop)]
    for w in 0..num_words {
        let base = w * 64;
        let (p0, p1, p2, p3) = unsafe {
            pack_word64_planes_avx512(
                _mm512_loadu_ps(ptr.add(base)),
                _mm512_loadu_ps(ptr.add(base + 16)),
                _mm512_loadu_ps(ptr.add(base + 32)),
                _mm512_loadu_ps(ptr.add(base + 48)),
                v_min_b,
                inv_delta_b,
            )
        };
        planes[0][w] = p0;
        planes[1][w] = p1;
        planes[2][w] = p2;
        planes[3][w] = p3;
    }

    QuantizedQueryMeta {
        vl: v_min,
        delta,
        sum_q,
    }
}

#[target_feature(enable = "avx512f,avx512dq")]
pub(super) unsafe fn pack_query_bits_diff_avx512(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    rot_diff: &mut Vec<f32>,
    planes: &mut [Vec<u64>; 4],
) -> QuantizedQueryMeta {
    use std::arch::x86_64::*;

    let len = rot_q.len();
    let num_words = len / 64;
    let q_ptr = rot_q.as_ptr();
    let c_ptr = rot_c_bytes.as_ptr() as *const f32;

    // Fast in-register path for the overwhelmingly common `dim <= 128` (`num_words <= 2`) case:
    // keep all 64/128 subtracted diffs live in ZMM registers, avoiding a write + reload of `rot_diff`.
    let mut v_min_vec = _mm512_set1_ps(f32::INFINITY);
    let mut v_max_vec = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut sum_lo = _mm512_setzero_pd();
    let mut sum_hi = _mm512_setzero_pd();

    macro_rules! load_diff {
        ($idx:expr) => {{
            let qv = unsafe { _mm512_loadu_ps(q_ptr.add($idx * 16)) };
            let cv = unsafe { _mm512_loadu_ps(c_ptr.add($idx * 16)) };
            let dv = _mm512_sub_ps(qv, cv);
            v_min_vec = _mm512_min_ps(v_min_vec, dv);
            v_max_vec = _mm512_max_ps(v_max_vec, dv);
            sum_lo = _mm512_add_pd(sum_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(dv)));
            sum_hi = _mm512_add_pd(sum_hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(dv)));
            dv
        }};
    }

    if num_words == 2 {
        let d0 = load_diff!(0);
        let d1 = load_diff!(1);
        let d2 = load_diff!(2);
        let d3 = load_diff!(3);
        let d4 = load_diff!(4);
        let d5 = load_diff!(5);
        let d6 = load_diff!(6);
        let d7 = load_diff!(7);

        let v_min = _mm512_reduce_min_ps(v_min_vec);
        let v_max = _mm512_reduce_max_ps(v_max_vec);
        let sum_q = (_mm512_reduce_add_pd(_mm512_add_pd(sum_lo, sum_hi))) as f32;
        let span = v_max - v_min;
        if span <= 1e-12 {
            for plane in planes.iter_mut() {
                plane.resize(2, 0);
                plane.fill(0);
            }
            return QuantizedQueryMeta {
                vl: v_min,
                delta: 0.0,
                sum_q,
            };
        }
        let delta = span / 15.0;
        let inv_delta = 15.0 / span;
        for plane in planes.iter_mut() {
            plane.resize(2, 0);
        }
        let v_min_b = _mm512_set1_ps(v_min);
        let inv_delta_b = _mm512_set1_ps(inv_delta);

        let (a0, a1, a2, a3) = unsafe {
            pack_word64_planes_avx512(d0, d1, d2, d3, v_min_b, inv_delta_b)
        };
        let (b0, b1, b2, b3) = unsafe {
            pack_word64_planes_avx512(d4, d5, d6, d7, v_min_b, inv_delta_b)
        };
        planes[0][0] = a0;
        planes[0][1] = b0;
        planes[1][0] = a1;
        planes[1][1] = b1;
        planes[2][0] = a2;
        planes[2][1] = b2;
        planes[3][0] = a3;
        planes[3][1] = b3;
        return QuantizedQueryMeta {
            vl: v_min,
            delta,
            sum_q,
        };
    }

    rot_diff.resize(len, 0.0);
    let diff_ptr = rot_diff.as_mut_ptr();
    for w in 0..num_words {
        let base = w * 64;
        for chunk in 0..4 {
            let off = base + chunk * 16;
            let qv = unsafe { _mm512_loadu_ps(q_ptr.add(off)) };
            let cv = unsafe { _mm512_loadu_ps(c_ptr.add(off)) };
            let dv = _mm512_sub_ps(qv, cv);
            unsafe { _mm512_storeu_ps(diff_ptr.add(off), dv) };
        }
    }
    unsafe { pack_query_bits_avx512(rot_diff, planes) }
}

/// Quantize `rot_q - rot_c` into 4-bit values (`0..15`) with AVX-512F, without materializing
/// `rot_diff`. The `len == 128` fast path keeps all eight ZMM diff registers live.
#[target_feature(enable = "avx512f,avx512dq")]
pub(super) unsafe fn pack_query_values_diff_avx512(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    q_values: &mut [u8],
) -> QuantizedQueryMeta {
    use std::arch::x86_64::*;

    let len = rot_q.len();
    debug_assert_eq!(len, q_values.len());
    debug_assert_eq!(len * 4, rot_c_bytes.len());
    debug_assert_eq!(len % 16, 0);
    let q_ptr = rot_q.as_ptr();
    let c_ptr = rot_c_bytes.as_ptr() as *const f32;
    let out_ptr = q_values.as_mut_ptr();

    let mut v_min_vec = _mm512_set1_ps(f32::INFINITY);
    let mut v_max_vec = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut sum_lo = _mm512_setzero_pd();
    let mut sum_hi = _mm512_setzero_pd();

    macro_rules! load_diff {
        ($idx:expr) => {{
            let qv = unsafe { _mm512_loadu_ps(q_ptr.add($idx * 16)) };
            let cv = unsafe { _mm512_loadu_ps(c_ptr.add($idx * 16)) };
            let dv = _mm512_sub_ps(qv, cv);
            v_min_vec = _mm512_min_ps(v_min_vec, dv);
            v_max_vec = _mm512_max_ps(v_max_vec, dv);
            sum_lo = _mm512_add_pd(sum_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(dv)));
            sum_hi = _mm512_add_pd(
                sum_hi,
                _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(dv)),
            );
            dv
        }};
    }

    if len == 128 {
        let d0 = load_diff!(0);
        let d1 = load_diff!(1);
        let d2 = load_diff!(2);
        let d3 = load_diff!(3);
        let d4 = load_diff!(4);
        let d5 = load_diff!(5);
        let d6 = load_diff!(6);
        let d7 = load_diff!(7);

        let v_min = _mm512_reduce_min_ps(v_min_vec);
        let v_max = _mm512_reduce_max_ps(v_max_vec);
        let sum_q = _mm512_reduce_add_pd(_mm512_add_pd(sum_lo, sum_hi)) as f32;
        let span = v_max - v_min;
        if span <= 1e-12 {
            q_values.fill(0);
            return QuantizedQueryMeta {
                vl: v_min,
                delta: 0.0,
                sum_q,
            };
        }
        let delta = span / 15.0;
        let inv_delta = 15.0 / span;
        let v_min_b = _mm512_set1_ps(v_min);
        let inv_delta_b = _mm512_set1_ps(inv_delta);
        let half_down = _mm512_set1_ps(0.5f32.next_down());
        let zero_i = _mm512_setzero_si512();
        let fifteen_i = _mm512_set1_epi32(15);
        let quantize = |dv: __m512| -> __m128i {
            let scaled = _mm512_mul_ps(_mm512_sub_ps(dv, v_min_b), inv_delta_b);
            let rounded = _mm512_cvttps_epi32(_mm512_add_ps(scaled, half_down));
            let clamped =
                _mm512_min_epi32(_mm512_max_epi32(rounded, zero_i), fifteen_i);
            _mm512_cvtepi32_epi8(clamped)
        };
        unsafe {
            _mm_storeu_si128(out_ptr.add(0) as *mut __m128i, quantize(d0));
            _mm_storeu_si128(out_ptr.add(16) as *mut __m128i, quantize(d1));
            _mm_storeu_si128(out_ptr.add(32) as *mut __m128i, quantize(d2));
            _mm_storeu_si128(out_ptr.add(48) as *mut __m128i, quantize(d3));
            _mm_storeu_si128(out_ptr.add(64) as *mut __m128i, quantize(d4));
            _mm_storeu_si128(out_ptr.add(80) as *mut __m128i, quantize(d5));
            _mm_storeu_si128(out_ptr.add(96) as *mut __m128i, quantize(d6));
            _mm_storeu_si128(out_ptr.add(112) as *mut __m128i, quantize(d7));
        }
        return QuantizedQueryMeta {
            vl: v_min,
            delta,
            sum_q,
        };
    }

    for chunk in 0..len / 16 {
        let _ = load_diff!(chunk);
    }
    let v_min = _mm512_reduce_min_ps(v_min_vec);
    let v_max = _mm512_reduce_max_ps(v_max_vec);
    let sum_q = _mm512_reduce_add_pd(_mm512_add_pd(sum_lo, sum_hi)) as f32;
    let span = v_max - v_min;
    if span <= 1e-12 {
        q_values.fill(0);
        return QuantizedQueryMeta {
            vl: v_min,
            delta: 0.0,
            sum_q,
        };
    }
    let delta = span / 15.0;
    let inv_delta = 15.0 / span;
    let v_min_b = _mm512_set1_ps(v_min);
    let inv_delta_b = _mm512_set1_ps(inv_delta);
    let half_down = _mm512_set1_ps(0.5f32.next_down());
    let zero_i = _mm512_setzero_si512();
    let fifteen_i = _mm512_set1_epi32(15);
    for chunk in 0..len / 16 {
        let off = chunk * 16;
        let dv = unsafe {
            _mm512_sub_ps(
                _mm512_loadu_ps(q_ptr.add(off)),
                _mm512_loadu_ps(c_ptr.add(off)),
            )
        };
        let scaled = _mm512_mul_ps(_mm512_sub_ps(dv, v_min_b), inv_delta_b);
        let rounded = _mm512_cvttps_epi32(_mm512_add_ps(scaled, half_down));
        let clamped = _mm512_min_epi32(_mm512_max_epi32(rounded, zero_i), fifteen_i);
        let packed = _mm512_cvtepi32_epi8(clamped);
        unsafe {
            _mm_storeu_si128(out_ptr.add(off) as *mut __m128i, packed);
        }
    }
    QuantizedQueryMeta {
        vl: v_min,
        delta,
        sum_q,
    }
}

const FASTSCAN_LUT_STACK_BYTES: usize = 1024;

/// Fill per-subquantizer Fastscan LUTs: `lut[s*16 + nib] = sum_j bit_j(nib) * q[4s+j]`.
#[inline]
fn fill_fastscan_lut(params: &super::FastscanLeafScoreParams<'_>, lut: &mut [u8]) {
    let groups = params.padded_dim / 4;
    debug_assert_eq!(lut.len(), groups * 16);
    for s in 0..groups {
        let dst = &mut lut[s * 16..s * 16 + 16];
        let q0 = params.q_values[s * 4];
        let q1 = params.q_values[s * 4 + 1];
        let q2 = params.q_values[s * 4 + 2];
        let q3 = params.q_values[s * 4 + 3];
        let q01 = q0 + q1;
        let q23 = q2 + q3;
        dst[0] = 0;
        dst[1] = q0;
        dst[2] = q1;
        dst[3] = q01;
        dst[4] = q2;
        dst[5] = q0 + q2;
        dst[6] = q1 + q2;
        dst[7] = q01 + q2;
        dst[8] = q3;
        dst[9] = q0 + q3;
        dst[10] = q1 + q3;
        dst[11] = q01 + q3;
        dst[12] = q23;
        dst[13] = q0 + q23;
        dst[14] = q1 + q23;
        dst[15] = q01 + q23;
    }
}

/// Build per-subquantizer Fastscan LUTs into a heap buffer (fallback for large dims).
fn fastscan_luts(params: &super::FastscanLeafScoreParams<'_>) -> Vec<u8> {
    let groups = params.padded_dim / 4;
    let mut lut = vec![0u8; groups * 16];
    fill_fastscan_lut(params, &mut lut);
    lut
}

/// Score a Fastscan v5 leaf using 16-slot AVX-512 chunk accumulation; surviving lanes
/// emitted as `(slot, dist, lower_bound)`.
#[target_feature(enable = "avx512f,avx512bw,avx2,ssse3,fma")]
pub(super) unsafe fn score_leaf_fastscan_avx512<
    const METRIC: u8,
    const MASKED: bool,
    F: FnMut(u32, f32, f32),
>(
    params: &super::FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    emit: &mut F,
) {
    use std::arch::x86_64::*;
    use super::scalar::read_factor_at;

    let n = params.slot_cap;
    let groups = params.padded_dim / 4;
    debug_assert_eq!(groups % 2, 0);
    let blocks = n.div_ceil(32);
    let mut lut_stack = [0u8; FASTSCAN_LUT_STACK_BYTES];
    let lut_heap;
    let lut_slice: &[u8] = if groups * 16 <= FASTSCAN_LUT_STACK_BYTES {
        let slice = &mut lut_stack[..groups * 16];
        fill_fastscan_lut(params, slice);
        slice
    } else {
        lut_heap = fastscan_luts(params);
        &lut_heap
    };
    let lut_ptr = lut_slice.as_ptr();
    let codes_ptr = params.codes_bytes.as_ptr();
    let res_ptr = params.res_norm_sqs_bytes.as_ptr();
    let scales_ptr = params.scales_bytes.as_ptr();
    let ferr_ptr = params.f_errors_bytes.as_ptr();
    let factors_f16 = params.factors_f16;

    let v_vl = _mm512_set1_ps(params.vl);
    let v_delta = _mm512_set1_ps(params.delta);
    let v_two = _mm512_set1_ps(2.0);
    let v_sum_q = _mm512_set1_ps(params.sum_q);
    let v_inv_sqrt = _mm512_set1_ps(params.inv_sqrt_padded_dim);
    let v_q_res_sq = _mm512_set1_ps(params.q_res_norm_sq);
    let v_half = _mm512_set1_ps(0.5);
    let v_zero = _mm512_setzero_ps();
    let v_zero_res_dist = _mm512_set1_ps(params.zero_res_dist);
    let v_g = _mm512_set1_ps(params.g_error);
    let v_err_scale = _mm512_set1_ps(if METRIC == METRIC_L2 { 2.0 } else { 1.0 });
    let v_thr = _mm512_set1_ps(params.prune_threshold.unwrap_or(f32::INFINITY));
    let mask0f512 = _mm512_set1_epi8(0x0F);
    let mask0f256 = _mm256_set1_epi8(0x0F);
    let pop_lut128 = unsafe {
        _mm_loadu_si128(super::NIBBLE_POPCOUNT_LUT.as_ptr() as *const __m128i)
    };
    let pop_lut512 = _mm512_broadcast_i32x4(pop_lut128);
    let pop_lut256 = _mm256_broadcastsi128_si256(pop_lut128);

    let padded8 = n.next_multiple_of(8);

    for block in 0..blocks {
        unsafe {
            // Weighted-query accumulators (u16 lanes, 16 slots per chunk).
            let mut acc_e_lo = _mm512_setzero_si512();
            let mut acc_e_hi = _mm512_setzero_si512();
            let mut acc_o_lo = _mm512_setzero_si512();
            let mut acc_o_hi = _mm512_setzero_si512();
            // On-the-fly code-popcount accumulators (`p_x`), same lane layout.
            let mut acc_px_e_lo = _mm512_setzero_si512();
            let mut acc_px_e_hi = _mm512_setzero_si512();
            let mut acc_px_o_lo = _mm512_setzero_si512();
            let mut acc_px_o_hi = _mm512_setzero_si512();
            let block_ptr = codes_ptr.add(block * groups * 16);
            let mut s = 0usize;
            while s < groups {
                let batch_end = (s + 16).min(groups);
                let mut sum_e = _mm512_setzero_si512();
                let mut sum_o = _mm512_setzero_si512();
                let mut sum_px_e = _mm512_setzero_si512();
                let mut sum_px_o = _mm512_setzero_si512();
                while s < batch_end {
                    if s + 4 <= groups {
                        let packed =
                            _mm512_loadu_si512(block_ptr.add(s * 16) as *const __m512i);
                        let lut512 =
                            _mm512_loadu_si512(lut_ptr.add(s * 16) as *const __m512i);
                        let even_idx = _mm512_and_si512(packed, mask0f512);
                        let odd_idx =
                            _mm512_and_si512(_mm512_srli_epi16::<4>(packed), mask0f512);
                        sum_e = _mm512_add_epi8(
                            sum_e,
                            _mm512_shuffle_epi8(lut512, even_idx),
                        );
                        sum_o = _mm512_add_epi8(
                            sum_o,
                            _mm512_shuffle_epi8(lut512, odd_idx),
                        );
                        sum_px_e = _mm512_add_epi8(
                            sum_px_e,
                            _mm512_shuffle_epi8(pop_lut512, even_idx),
                        );
                        sum_px_o = _mm512_add_epi8(
                            sum_px_o,
                            _mm512_shuffle_epi8(pop_lut512, odd_idx),
                        );
                    } else {
                        debug_assert_eq!(groups - s, 2);
                        let packed =
                            _mm256_loadu_si256(block_ptr.add(s * 16) as *const __m256i);
                        let lut256 =
                            _mm256_loadu_si256(lut_ptr.add(s * 16) as *const __m256i);
                        let even_idx = _mm256_and_si256(packed, mask0f256);
                        let odd_idx =
                            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f256);
                        let even_q = _mm256_shuffle_epi8(lut256, even_idx);
                        let odd_q = _mm256_shuffle_epi8(lut256, odd_idx);
                        let even_px = _mm256_shuffle_epi8(pop_lut256, even_idx);
                        let odd_px = _mm256_shuffle_epi8(pop_lut256, odd_idx);
                        let mut tail_e = [0u8; 64];
                        let mut tail_o = [0u8; 64];
                        let mut tail_pe = [0u8; 64];
                        let mut tail_po = [0u8; 64];
                        _mm256_storeu_si256(tail_e.as_mut_ptr() as *mut __m256i, even_q);
                        _mm256_storeu_si256(tail_o.as_mut_ptr() as *mut __m256i, odd_q);
                        _mm256_storeu_si256(tail_pe.as_mut_ptr() as *mut __m256i, even_px);
                        _mm256_storeu_si256(tail_po.as_mut_ptr() as *mut __m256i, odd_px);
                        sum_e = _mm512_add_epi8(
                            sum_e,
                            _mm512_loadu_si512(tail_e.as_ptr() as *const __m512i),
                        );
                        sum_o = _mm512_add_epi8(
                            sum_o,
                            _mm512_loadu_si512(tail_o.as_ptr() as *const __m512i),
                        );
                        sum_px_e = _mm512_add_epi8(
                            sum_px_e,
                            _mm512_loadu_si512(tail_pe.as_ptr() as *const __m512i),
                        );
                        sum_px_o = _mm512_add_epi8(
                            sum_px_o,
                            _mm512_loadu_si512(tail_po.as_ptr() as *const __m512i),
                        );
                    }
                    s += 4;
                }
                acc_e_lo = _mm512_add_epi16(
                    acc_e_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sum_e)),
                );
                acc_e_hi = _mm512_add_epi16(
                    acc_e_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(sum_e)),
                );
                acc_o_lo = _mm512_add_epi16(
                    acc_o_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sum_o)),
                );
                acc_o_hi = _mm512_add_epi16(
                    acc_o_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(sum_o)),
                );
                acc_px_e_lo = _mm512_add_epi16(
                    acc_px_e_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sum_px_e)),
                );
                acc_px_e_hi = _mm512_add_epi16(
                    acc_px_e_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(sum_px_e)),
                );
                acc_px_o_lo = _mm512_add_epi16(
                    acc_px_o_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sum_px_o)),
                );
                acc_px_o_hi = _mm512_add_epi16(
                    acc_px_o_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(sum_px_o)),
                );
            }

            let even16 = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_e_lo),
                    _mm512_extracti64x4_epi64::<1>(acc_e_lo),
                ),
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_e_hi),
                    _mm512_extracti64x4_epi64::<1>(acc_e_hi),
                ),
            );
            let odd16 = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_o_lo),
                    _mm512_extracti64x4_epi64::<1>(acc_o_lo),
                ),
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_o_hi),
                    _mm512_extracti64x4_epi64::<1>(acc_o_hi),
                ),
            );
            let unpack_lo = _mm256_unpacklo_epi16(even16, odd16);
            let unpack_hi = _mm256_unpackhi_epi16(even16, odd16);
            let wp0_u16 = _mm256_permute2x128_si256::<0x20>(unpack_lo, unpack_hi);
            let wp1_u16 = _mm256_permute2x128_si256::<0x31>(unpack_lo, unpack_hi);
            let wp0_f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(wp0_u16));
            let wp1_f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(wp1_u16));

            let px_even16 = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_px_e_lo),
                    _mm512_extracti64x4_epi64::<1>(acc_px_e_lo),
                ),
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_px_e_hi),
                    _mm512_extracti64x4_epi64::<1>(acc_px_e_hi),
                ),
            );
            let px_odd16 = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_px_o_lo),
                    _mm512_extracti64x4_epi64::<1>(acc_px_o_lo),
                ),
                _mm256_add_epi16(
                    _mm512_castsi512_si256(acc_px_o_hi),
                    _mm512_extracti64x4_epi64::<1>(acc_px_o_hi),
                ),
            );
            let px_unpack_lo = _mm256_unpacklo_epi16(px_even16, px_odd16);
            let px_unpack_hi = _mm256_unpackhi_epi16(px_even16, px_odd16);
            let px0_u16 = _mm256_permute2x128_si256::<0x20>(px_unpack_lo, px_unpack_hi);
            let px1_u16 = _mm256_permute2x128_si256::<0x31>(px_unpack_lo, px_unpack_hi);
            let px0_f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(px0_u16));
            let px1_f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(px1_u16));

            // Vectorized finish + register pruning over two 16-slot chunks.
            for chunk in 0..2 {
                let slot0 = block * 32 + chunk * 16;
                let valid_mask = if slot0 >= n {
                    0u32
                } else if slot0 + 16 <= n {
                    0xFFFFu32
                } else {
                    (1u32 << (n - slot0)) - 1
                };
                let allowed_mask = if MASKED {
                    if valid_mask == 0 {
                        0u32
                    } else {
                        ((allowed_slots[slot0 / 64] >> (slot0 % 64)) & 0xFFFF) as u32
                    }
                } else {
                    0xFFFFu32
                };
                let lane_mask = valid_mask & allowed_mask;
                if lane_mask == 0 {
                    continue;
                }
                let in_range = slot0 + 16 <= padded8;
                let px_chunk = if chunk == 0 { px0_f } else { px1_f };
                let (v_res, v_scale, v_ferr, px_f) = if in_range {
                    let res = if factors_f16 {
                        _mm512_cvtph_ps(_mm256_loadu_si256(
                            res_ptr.add(slot0 * 2) as *const __m256i,
                        ))
                    } else {
                        _mm512_loadu_ps(res_ptr.add(slot0 * 4) as *const f32)
                    };
                    let scale = if factors_f16 {
                        _mm512_cvtph_ps(_mm256_loadu_si256(
                            scales_ptr.add(slot0 * 2) as *const __m256i,
                        ))
                    } else {
                        _mm512_loadu_ps(scales_ptr.add(slot0 * 4) as *const f32)
                    };
                    let ferr = if factors_f16 {
                        _mm512_cvtph_ps(_mm256_loadu_si256(
                            ferr_ptr.add(slot0 * 2) as *const __m256i,
                        ))
                    } else {
                        _mm512_loadu_ps(ferr_ptr.add(slot0 * 4) as *const f32)
                    };
                    (res, scale, ferr, px_chunk)
                } else {
                    let mut res = [0.0f32; 16];
                    let mut scales = [0.0f32; 16];
                    let mut ferrs = [0.0f32; 16];
                    for l in 0..16 {
                        let slot = slot0 + l;
                        if slot < padded8 {
                            res[l] = read_factor_at(
                                params.res_norm_sqs_bytes,
                                factors_f16,
                                slot,
                            );
                            scales[l] = read_factor_at(
                                params.scales_bytes,
                                factors_f16,
                                slot,
                            );
                            ferrs[l] = read_factor_at(
                                params.f_errors_bytes,
                                factors_f16,
                                slot,
                            );
                        }
                    }
                    let mut px = [0.0f32; 16];
                    _mm512_storeu_ps(px.as_mut_ptr(), px_chunk);
                    (
                        _mm512_loadu_ps(res.as_ptr()),
                        _mm512_loadu_ps(scales.as_ptr()),
                        _mm512_loadu_ps(ferrs.as_ptr()),
                        _mm512_loadu_ps(px.as_ptr()),
                    )
                };
                let wp_f = if chunk == 0 { wp0_f } else { wp1_f };
                let sum_x_q = _mm512_fmadd_ps(v_delta, wp_f, _mm512_mul_ps(v_vl, px_f));
                let o_bar_dot_q =
                    _mm512_mul_ps(_mm512_fmsub_ps(v_two, sum_x_q, v_sum_q), v_inv_sqrt);
                let est_r_dot_q = _mm512_mul_ps(v_scale, o_bar_dot_q);
                let raw_dist = match METRIC {
                    METRIC_L2 => {
                        let d =
                            _mm512_fnmadd_ps(v_two, est_r_dot_q, _mm512_add_ps(v_res, v_q_res_sq));
                        _mm512_max_ps(v_zero, d)
                    }
                    METRIC_COSINE => {
                        let d =
                            _mm512_fnmadd_ps(v_two, est_r_dot_q, _mm512_add_ps(v_res, v_q_res_sq));
                        _mm512_max_ps(v_zero, _mm512_mul_ps(v_half, d))
                    }
                    _ => _mm512_sub_ps(v_zero_res_dist, est_r_dot_q),
                };
                let zero_m = _mm512_cmp_ps_mask(v_res, v_zero, _CMP_EQ_OQ);
                let dist = _mm512_mask_mov_ps(raw_dist, zero_m, v_zero_res_dist);
                let err = _mm512_mul_ps(_mm512_mul_ps(v_err_scale, v_ferr), v_g);
                let mut lb = _mm512_sub_ps(dist, err);
                if METRIC != super::METRIC_DOT {
                    lb = _mm512_max_ps(lb, v_zero);
                }
                let keep_raw = _mm512_cmp_ps_mask(lb, v_thr, _CMP_LE_OQ) as u32;
                let keep = keep_raw & lane_mask;
                if keep != 0 {
                    let mut dists = [0.0f32; 16];
                    let mut lbs = [0.0f32; 16];
                    _mm512_storeu_ps(dists.as_mut_ptr(), dist);
                    _mm512_storeu_ps(lbs.as_mut_ptr(), lb);
                    let mut m = keep;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        m &= m - 1;
                        emit((slot0 + l) as u32, dists[l], lbs[l]);
                    }
                }
            }
        }
    }
}

/// Build an AVX2 lane mask from 8 low-bit flags (`-1` per set lane, `0` otherwise).
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mask8_from_bits(bits: u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castsi256_ps(_mm256_setr_epi32(
        if bits & 1 != 0 { -1 } else { 0 },
        if bits & 2 != 0 { -1 } else { 0 },
        if bits & 4 != 0 { -1 } else { 0 },
        if bits & 8 != 0 { -1 } else { 0 },
        if bits & 16 != 0 { -1 } else { 0 },
        if bits & 32 != 0 { -1 } else { 0 },
        if bits & 64 != 0 { -1 } else { 0 },
        if bits & 128 != 0 { -1 } else { 0 },
    ))
}

/// Score a Fastscan v5 leaf using 8-slot AVX2+FMA+F16C chunk accumulation; surviving lanes
/// emitted as `(slot, dist, lower_bound)`.
#[target_feature(enable = "avx2,ssse3,fma,f16c")]
pub(super) unsafe fn score_leaf_fastscan_avx2<
    const METRIC: u8,
    const MASKED: bool,
    F: FnMut(u32, f32, f32),
>(
    params: &super::FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    emit: &mut F,
) {
    use std::arch::x86_64::*;
    use super::scalar::read_factor_at;

    let n = params.slot_cap;
    let groups = params.padded_dim / 4;
    let blocks = n.div_ceil(32);
    let mut lut_stack = [0u8; FASTSCAN_LUT_STACK_BYTES];
    let lut_heap;
    let lut_slice: &[u8] = if groups * 16 <= FASTSCAN_LUT_STACK_BYTES {
        let slice = &mut lut_stack[..groups * 16];
        fill_fastscan_lut(params, slice);
        slice
    } else {
        lut_heap = fastscan_luts(params);
        &lut_heap
    };
    let lut_ptr = lut_slice.as_ptr();
    let codes_ptr = params.codes_bytes.as_ptr();
    let res_ptr = params.res_norm_sqs_bytes.as_ptr();
    let scales_ptr = params.scales_bytes.as_ptr();
    let ferr_ptr = params.f_errors_bytes.as_ptr();
    let factors_f16 = params.factors_f16;

    let v_vl = _mm256_set1_ps(params.vl);
    let v_delta = _mm256_set1_ps(params.delta);
    let v_two = _mm256_set1_ps(2.0);
    let v_sum_q = _mm256_set1_ps(params.sum_q);
    let v_inv_sqrt = _mm256_set1_ps(params.inv_sqrt_padded_dim);
    let v_q_res_sq = _mm256_set1_ps(params.q_res_norm_sq);
    let v_half = _mm256_set1_ps(0.5);
    let v_zero = _mm256_setzero_ps();
    let v_zero_res_dist = _mm256_set1_ps(params.zero_res_dist);
    let v_g = _mm256_set1_ps(params.g_error);
    let v_err_scale = _mm256_set1_ps(if METRIC == METRIC_L2 { 2.0 } else { 1.0 });
    let v_thr = _mm256_set1_ps(params.prune_threshold.unwrap_or(f32::INFINITY));
    let mask0f = _mm_set1_epi8(0x0F);
    let pop_lut = unsafe {
        _mm_loadu_si128(super::NIBBLE_POPCOUNT_LUT.as_ptr() as *const __m128i)
    };
    let padded8 = n.next_multiple_of(8);

    for block in 0..blocks {
        unsafe {
            let mut acc_qe = _mm256_setzero_si256();
            let mut acc_qo = _mm256_setzero_si256();
            let mut acc_px_e = _mm256_setzero_si256();
            let mut acc_px_o = _mm256_setzero_si256();
            let block_ptr = codes_ptr.add(block * groups * 16);
            for s in 0..groups {
                let packed = _mm_loadu_si128(block_ptr.add(s * 16) as *const __m128i);
                let lut128 = _mm_loadu_si128(lut_ptr.add(s * 16) as *const __m128i);
                let even_idx = _mm_and_si128(packed, mask0f);
                let odd_idx = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);
                let even_q = _mm_shuffle_epi8(lut128, even_idx);
                let odd_q = _mm_shuffle_epi8(lut128, odd_idx);
                let even_px = _mm_shuffle_epi8(pop_lut, even_idx);
                let odd_px = _mm_shuffle_epi8(pop_lut, odd_idx);
                acc_qe = _mm256_add_epi16(acc_qe, _mm256_cvtepu8_epi16(even_q));
                acc_qo = _mm256_add_epi16(acc_qo, _mm256_cvtepu8_epi16(odd_q));
                acc_px_e = _mm256_add_epi16(acc_px_e, _mm256_cvtepu8_epi16(even_px));
                acc_px_o = _mm256_add_epi16(acc_px_o, _mm256_cvtepu8_epi16(odd_px));
            }
            let mut ew = [0u16; 16];
            let mut ow = [0u16; 16];
            let mut pxe = [0u16; 16];
            let mut pxo = [0u16; 16];
            _mm256_storeu_si256(ew.as_mut_ptr() as *mut __m256i, acc_qe);
            _mm256_storeu_si256(ow.as_mut_ptr() as *mut __m256i, acc_qo);
            _mm256_storeu_si256(pxe.as_mut_ptr() as *mut __m256i, acc_px_e);
            _mm256_storeu_si256(pxo.as_mut_ptr() as *mut __m256i, acc_px_o);

            let mut weighted = [0u32; 32];
            let mut pops = [0u32; 32];
            for lane in 0..32 {
                if lane & 1 == 0 {
                    weighted[lane] = ew[lane / 2] as u32;
                    pops[lane] = pxe[lane / 2] as u32;
                } else {
                    weighted[lane] = ow[lane / 2] as u32;
                    pops[lane] = pxo[lane / 2] as u32;
                }
            }

            for chunk in 0..4 {
                let slot0 = block * 32 + chunk * 8;
                let in_range = slot0 + 8 <= padded8;
                let (v_res, v_scale, v_ferr) = if in_range {
                    let load = |ptr: *const u8| -> __m256 {
                        if factors_f16 {
                            _mm256_cvtph_ps(_mm_loadu_si128(
                                ptr.add(slot0 * 2) as *const __m128i,
                            ))
                        } else {
                            _mm256_loadu_ps(ptr.add(slot0 * 4) as *const f32)
                        }
                    };
                    (
                        load(res_ptr),
                        load(scales_ptr),
                        load(ferr_ptr),
                    )
                } else {
                    let mut res = [0.0f32; 8];
                    let mut scales = [0.0f32; 8];
                    let mut ferrs = [0.0f32; 8];
                    for l in 0..8 {
                        let slot = slot0 + l;
                        if slot < padded8 {
                            res[l] = read_factor_at(
                                params.res_norm_sqs_bytes,
                                factors_f16,
                                slot,
                            );
                            scales[l] = read_factor_at(
                                params.scales_bytes,
                                factors_f16,
                                slot,
                            );
                            ferrs[l] = read_factor_at(
                                params.f_errors_bytes,
                                factors_f16,
                                slot,
                            );
                        }
                    }
                    (
                        _mm256_loadu_ps(res.as_ptr()),
                        _mm256_loadu_ps(scales.as_ptr()),
                        _mm256_loadu_ps(ferrs.as_ptr()),
                    )
                };
                let mut wp = [0u32; 8];
                wp.copy_from_slice(&weighted[chunk * 8..chunk * 8 + 8]);
                let wp_f = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                    wp.as_ptr() as *const __m256i,
                ));
                let mut pp = [0u32; 8];
                pp.copy_from_slice(&pops[chunk * 8..chunk * 8 + 8]);
                let px_f = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                    pp.as_ptr() as *const __m256i,
                ));
                let sum_x_q = _mm256_fmadd_ps(v_delta, wp_f, _mm256_mul_ps(v_vl, px_f));
                let o_bar_dot_q =
                    _mm256_mul_ps(_mm256_fmsub_ps(v_two, sum_x_q, v_sum_q), v_inv_sqrt);
                let est_r_dot_q = _mm256_mul_ps(v_scale, o_bar_dot_q);
                let raw_dist = match METRIC {
                    METRIC_L2 => {
                        let d =
                            _mm256_fnmadd_ps(v_two, est_r_dot_q, _mm256_add_ps(v_res, v_q_res_sq));
                        _mm256_max_ps(v_zero, d)
                    }
                    METRIC_COSINE => {
                        let d =
                            _mm256_fnmadd_ps(v_two, est_r_dot_q, _mm256_add_ps(v_res, v_q_res_sq));
                        _mm256_max_ps(v_zero, _mm256_mul_ps(v_half, d))
                    }
                    _ => _mm256_sub_ps(v_zero_res_dist, est_r_dot_q),
                };
                let zero_mask = _mm256_cmp_ps(v_res, v_zero, _CMP_EQ_OQ);
                let dist = _mm256_blendv_ps(raw_dist, v_zero_res_dist, zero_mask);
                let err = _mm256_mul_ps(_mm256_mul_ps(v_err_scale, v_ferr), v_g);
                let mut lb = _mm256_sub_ps(dist, err);
                if METRIC != super::METRIC_DOT {
                    lb = _mm256_max_ps(lb, v_zero);
                }
                let keep_mask =
                    _mm256_movemask_ps(_mm256_cmp_ps(lb, v_thr, _CMP_LE_OQ)) as u32;
                let mut dists = [0.0f32; 8];
                let mut lbs = [0.0f32; 8];
                _mm256_storeu_ps(dists.as_mut_ptr(), dist);
                _mm256_storeu_ps(lbs.as_mut_ptr(), lb);
                let mut m = keep_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let slot = slot0 + l;
                    if slot >= n {
                        continue;
                    }
                    if MASKED && ((allowed_slots[slot / 64] >> (slot % 64)) & 1) == 0 {
                        continue;
                    }
                    emit(slot as u32, dists[l], lbs[l]);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn refine_ex1_avx512<const METRIC: u8>(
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
    use std::arch::x86_64::*;
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut xor_pop = 0u32;
    let ptr = rot_q_diff.as_ptr();
    for w in 0..c1_words.len() {
        let a = c1_words[w];
        let b = cex_words[w];
        xor_pop += (a ^ b).count_ones();
        for c in 0..4usize {
            let off = w * 64 + c * 16;
            let v = unsafe { _mm512_loadu_ps(ptr.add(off)) };
            let m1 = ((a >> (c * 16)) & 0xFFFF) as u16;
            let m2 = ((b >> (c * 16)) & 0xFFFF) as u16;
            acc1 = _mm512_mask_add_ps(acc1, m1, acc1, v);
            acc2 = _mm512_mask_add_ps(acc2, m2, acc2, v);
        }
    }
    let sum_c1 = _mm512_reduce_add_ps(acc1);
    let sum_cex = _mm512_reduce_add_ps(acc2);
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

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn refine_ex1_avx2<const METRIC: u8>(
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
    use std::arch::x86_64::*;
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut xor_pop = 0u32;
    let ptr = rot_q_diff.as_ptr();
    for w in 0..c1_words.len() {
        let a = c1_words[w];
        let b = cex_words[w];
        xor_pop += (a ^ b).count_ones();
        for c in 0..8usize {
            let off = w * 64 + c * 8;
            let v = unsafe { _mm256_loadu_ps(ptr.add(off)) };
            let m1 = unsafe { mask8_from_bits(((a >> (c * 8)) & 0xFF) as u8) };
            let m2 = unsafe { mask8_from_bits(((b >> (c * 8)) & 0xFF) as u8) };
            acc1 = _mm256_add_ps(acc1, _mm256_and_ps(v, m1));
            acc2 = _mm256_add_ps(acc2, _mm256_and_ps(v, m2));
        }
    }
    let mut arr = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), acc1) };
    let sum_c1: f32 = arr.iter().sum();
    unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), acc2) };
    let sum_cex: f32 = arr.iter().sum();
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

/// Read one leaf factor (`f16` via F16C or little-endian `f32`) at `slot` from `ptr`.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
macro_rules! read_x86_factor {
    ($ptr:expr, $slot:expr, $factors_f16:expr) => {{
        let ptr: *const u8 = $ptr;
        let slot: usize = $slot;
        if $factors_f16 {
            let bits = unsafe { (ptr.add(slot * 2) as *const u16).read_unaligned() };
            let half = std::arch::x86_64::_mm_cvtsi32_si128(bits as i32);
            std::arch::x86_64::_mm_cvtss_f32(std::arch::x86_64::_mm_cvtph_ps(half))
        } else {
            let bits = unsafe { (ptr.add(slot * 4) as *const u32).read_unaligned() };
            f32::from_bits(u32::from_le(bits))
        }
    }};
}

/// Extract one 16-group 1-bit code word for a 128-dim leaf slot directly from transposed
/// `codes_bytes` without materializing intermediate buffers.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline(always)]
unsafe fn load_c1_word_128(
    codes_ptr: *const u8,
    base: usize,
    byte_in_block: usize,
    shift: u32,
    word_off: usize,
) -> u64 {
    macro_rules! pack_nib {
        ($g:expr) => {{
            let g: usize = $g;
            let byte = unsafe {
                *codes_ptr.add(base + word_off + g * 16 + byte_in_block)
            };
            (((byte >> shift) & 0x0F) as u64) << (g * 4)
        }};
    }
    pack_nib!(0)
        | pack_nib!(1)
        | pack_nib!(2)
        | pack_nib!(3)
        | pack_nib!(4)
        | pack_nib!(5)
        | pack_nib!(6)
        | pack_nib!(7)
        | pack_nib!(8)
        | pack_nib!(9)
        | pack_nib!(10)
        | pack_nib!(11)
        | pack_nib!(12)
        | pack_nib!(13)
        | pack_nib!(14)
        | pack_nib!(15)
}

/// Batched AVX-512 2-bit refinement dispatch: specialized 128-dim register-resident query
/// path or the generic per-slot AVX-512 helper for other padded dimensions.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,f16c")]
pub(super) unsafe fn refine_ex1_fastscan_slots_avx512<const METRIC: u8>(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    if params.padded_dim == 128 && params.rabitq_words == 2 {
        unsafe {
            refine_ex1_fastscan_slots_avx512_dim128::<METRIC>(
                params,
                slot_hits,
                out,
                ex1_refined_count,
            )
        };
    } else {
        unsafe {
            refine_ex1_fastscan_slots_avx512_generic::<METRIC>(
                params,
                slot_hits,
                out,
                ex1_refined_count,
            )
        };
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn refine_ex1_fastscan_slots_avx512_dim128<const METRIC: u8>(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(params.padded_dim, 128);
    debug_assert_eq!(params.rabitq_words, 2);
    let q_ptr = params.rot_q_diff.as_ptr();
    let q0 = unsafe { _mm512_loadu_ps(q_ptr) };
    let q1 = unsafe { _mm512_loadu_ps(q_ptr.add(16)) };
    let q2 = unsafe { _mm512_loadu_ps(q_ptr.add(32)) };
    let q3 = unsafe { _mm512_loadu_ps(q_ptr.add(48)) };
    let q4 = unsafe { _mm512_loadu_ps(q_ptr.add(64)) };
    let q5 = unsafe { _mm512_loadu_ps(q_ptr.add(80)) };
    let q6 = unsafe { _mm512_loadu_ps(q_ptr.add(96)) };
    let q7 = unsafe { _mm512_loadu_ps(q_ptr.add(112)) };

    let res_ptr = params.res_norm_sqs_bytes.as_ptr();
    let ex_scales_ptr = params.ex_scales_bytes.as_ptr();
    let factors_f16 = params.factors_f16;
    let codes_ptr = params.codes_bytes.as_ptr();
    let ex_codes_ptr = params.ex_codes_bytes.as_ptr();
    let mut refined = 0usize;

    for hit in slot_hits {
        let slot = hit.slot as usize;
        let res_norm_sq = read_x86_factor!(res_ptr, slot, factors_f16);
        let (dist, lb) = if res_norm_sq <= 0.0 {
            (params.zero_res_dist, params.zero_res_dist)
        } else {
            let ex_scale = read_x86_factor!(ex_scales_ptr, slot, factors_f16);
            if ex_scale <= 0.0 {
                (hit.dist, hit.lower_bound)
            } else {
                refined += 1;
                let block = slot >> 5;
                let lane = slot & 31;
                let byte_in_block = (lane >> 1) & 15;
                let shift = ((lane & 1) << 2) as u32;
                let base = block * 512;
                let a0 = unsafe {
                    load_c1_word_128(codes_ptr, base, byte_in_block, shift, 0)
                };
                let a1 = unsafe {
                    load_c1_word_128(codes_ptr, base, byte_in_block, shift, 256)
                };
                let (b0, b1) = unsafe {
                    let p = ex_codes_ptr.add(slot * 16);
                    (
                        u64::from_le((p as *const u64).read_unaligned()),
                        u64::from_le((p.add(8) as *const u64).read_unaligned()),
                    )
                };
                let mut acc1 = _mm512_setzero_ps();
                let mut acc2 = _mm512_setzero_ps();
                let mut xor_pop = 0u32;

                xor_pop += (a0 ^ b0).count_ones();
                acc1 = _mm512_mask_add_ps(acc1, a0 as u16, acc1, q0);
                acc2 = _mm512_mask_add_ps(acc2, b0 as u16, acc2, q0);
                acc1 = _mm512_mask_add_ps(acc1, (a0 >> 16) as u16, acc1, q1);
                acc2 = _mm512_mask_add_ps(acc2, (b0 >> 16) as u16, acc2, q1);
                acc1 = _mm512_mask_add_ps(acc1, (a0 >> 32) as u16, acc1, q2);
                acc2 = _mm512_mask_add_ps(acc2, (b0 >> 32) as u16, acc2, q2);
                acc1 = _mm512_mask_add_ps(acc1, (a0 >> 48) as u16, acc1, q3);
                acc2 = _mm512_mask_add_ps(acc2, (b0 >> 48) as u16, acc2, q3);

                xor_pop += (a1 ^ b1).count_ones();
                acc1 = _mm512_mask_add_ps(acc1, a1 as u16, acc1, q4);
                acc2 = _mm512_mask_add_ps(acc2, b1 as u16, acc2, q4);
                acc1 = _mm512_mask_add_ps(acc1, (a1 >> 16) as u16, acc1, q5);
                acc2 = _mm512_mask_add_ps(acc2, (b1 >> 16) as u16, acc2, q5);
                acc1 = _mm512_mask_add_ps(acc1, (a1 >> 32) as u16, acc1, q6);
                acc2 = _mm512_mask_add_ps(acc2, (b1 >> 32) as u16, acc2, q6);
                acc1 = _mm512_mask_add_ps(acc1, (a1 >> 48) as u16, acc1, q7);
                acc2 = _mm512_mask_add_ps(acc2, (b1 >> 48) as u16, acc2, q7);

                let sum_c1 = _mm512_reduce_add_ps(acc1);
                let sum_cex = _mm512_reduce_add_ps(acc2);
                let xbar_norm_sq = (9 * 128u32).saturating_sub(8 * xor_pop);
                super::scalar::finish_ex1_dist::<METRIC>(
                    sum_c1,
                    sum_cex,
                    params.sum_rot_q,
                    res_norm_sq,
                    ex_scale,
                    xbar_norm_sq,
                    128,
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

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn refine_ex1_fastscan_slots_avx512_generic<const METRIC: u8>(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    let words = params.rabitq_words;
    let padded_dim = params.padded_dim;
    let res_ptr = params.res_norm_sqs_bytes.as_ptr();
    let ex_scales_ptr = params.ex_scales_bytes.as_ptr();
    let factors_f16 = params.factors_f16;
    let mut bufs = super::scalar::FastscanEx1WordBufs::new(words);
    let mut refined = 0usize;

    for hit in slot_hits {
        let slot = hit.slot as usize;
        let res_norm_sq = read_x86_factor!(res_ptr, slot, factors_f16);
        let (dist, lb) = if res_norm_sq <= 0.0 {
            (params.zero_res_dist, params.zero_res_dist)
        } else {
            let ex_scale = read_x86_factor!(ex_scales_ptr, slot, factors_f16);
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
                    refine_ex1_avx512::<METRIC>(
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

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn refine_ex1_fastscan_slots_avx2<const METRIC: u8>(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    let words = params.rabitq_words;
    let padded_dim = params.padded_dim;
    let res_ptr = params.res_norm_sqs_bytes.as_ptr();
    let ex_scales_ptr = params.ex_scales_bytes.as_ptr();
    let factors_f16 = params.factors_f16;
    let mut bufs = super::scalar::FastscanEx1WordBufs::new(words);
    let mut refined = 0usize;

    for hit in slot_hits {
        let slot = hit.slot as usize;
        let res_norm_sq = read_x86_factor!(res_ptr, slot, factors_f16);
        let (dist, lb) = if res_norm_sq <= 0.0 {
            (params.zero_res_dist, params.zero_res_dist)
        } else {
            let ex_scale = read_x86_factor!(ex_scales_ptr, slot, factors_f16);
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
                    refine_ex1_avx2::<METRIC>(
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
